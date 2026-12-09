"""Execute only embedded definitions and tiny tests, never the real-data cells."""
import ast
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

root=Path(__file__).resolve().parents[1]
notebook=json.loads((root/'notebooks/02_lsh_experiments.ipynb').read_text(encoding='utf8'))
namespace={'__name__':'__main__'}
for cell in notebook['cells']:
    if cell['cell_type']!='code':continue
    source=cell['source'];tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('src'):
            raise AssertionError('Notebook contains a local source import')
    assert not cell['outputs'] and cell['execution_count'] is None
    if cell['metadata']['tags'][0] in ['shared-core','shared-workflow','shared-checks']:
        exec(compile(source,'<standalone-notebook>','exec'),namespace)
java=shutil.which('java')
if not java:raise RuntimeError('Java required for tiny tests')
os.environ['JAVA_HOME']=str(Path(java).resolve().parent.parent)
os.environ['PYSPARK_PYTHON']=sys.executable
os.environ['PYSPARK_DRIVER_PYTHON']=sys.executable
os.environ['SPARK_LOCAL_IP']='127.0.0.1'
spark=(namespace['SparkSession'].builder.master('local[2]').appName('Standalone-member2-tiny-validation')
       .config('spark.sql.shuffle.partitions','2').config('spark.ui.showConsoleProgress','false').getOrCreate())
spark.sparkContext.setLogLevel('ERROR')
try:
    with tempfile.TemporaryDirectory(prefix='member2-tiny-') as temp:
        checked=namespace['tiny_checks'](spark,Path(temp)/'checks')
        print('Embedded notebook checks:',checked,flush=True)
        namespace['write_json'](root/'reports/member2_fixture_validation.json',{'passed':checked})
        # A 40-document corpus tests sampling and the entire workflow at size 20.
        Vectors=namespace['Vectors'];rows=[]
        for i in range(38):
            rows.append((f'd{i:03}', 'cat_a' if i%2 else 'cat_b',None,False,None,4,
                         Vectors.sparse(200,[i,i+40,i+80,i+120],[1.]*4)))
        for i in range(2):
            rows.append((f'd{i:03}_dup','cat_a' if i%2 else 'cat_b',f'd{i:03}',True,.05,4,
                         Vectors.sparse(200,[i,i+40,i+80,i+120],[1.]*4)))
        from pyspark.sql.types import StructType,StructField,StringType,BooleanType,DoubleType,IntegerType
        from pyspark.ml.linalg import VectorUDT
        schema=StructType([StructField('id',StringType()),StructField('primary_category',StringType()),StructField('source_id',StringType()),
             StructField('is_synthetic',BooleanType()),StructField('dup_drop_rate',DoubleType()),StructField('n_shingles',IntegerType()),StructField('features',VectorUDT())])
        corpus=spark.createDataFrame(rows,schema)
        out=Path(temp)/'integration';out.mkdir()
        namespace['write_frame'](corpus,out/'input')
        loaded=namespace['load_corpus'](spark,out/'input',expected_dimension=200)
        subset,membership=namespace['prepare_subset'](loaded,out,size=20)
        with namespace['RunGuard'](spark,out,600) as guard:
            ref=namespace['exact_reference'](subset,out/'exact',.8,[(20,1),(5,4),(1,20)],guard,block_size=3)
        assert ref['pairs_examined']==190
        results,winner=namespace['benchmark_subset'](subset,membership,out,[(20,1),(5,4),(1,20)],[42],timeout=300)
        assert all(r['status']=='complete' and r['precision_check'] for r in results),results
        assert winner is None  # tiny fixture cannot satisfy the 100-pair evidence requirement
        namespace['knn_demo'](subset,membership,out,k=5)
        namespace['render_report'](out,results,[(20,1),(5,4),(1,20)],[42],.8)
        assert namespace['run_full_corpus'](corpus,out,None,enabled=False) is None
        # Exercise full-run plumbing on 40 tiny rows, never the real corpus.
        status=namespace['run_full_corpus'](loaded,out,[5,4],enabled=True,timeout=300)
        assert status['status']=='complete',status
        assert status['documents']==40 and status['recall'] is None
        evidence={'embedded_checks':checked,'tiny_corpus_documents':40,'subset_documents':20,
                  'exact_pairs':190,'strategy_runs':len(results),'full_path_fixture_status':status['status'],
                  'real_subset_or_full_corpus_executed':False}
        dest=root/'reports/member2_notebook_validation.json'
        namespace['write_json'](dest,evidence)
        print(json.dumps(evidence,indent=2),flush=True)
finally:
    spark.stop()
