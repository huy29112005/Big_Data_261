"""Tiny acceptance fixtures, runnable locally or inside the notebook."""
import itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pyarrow.parquet as pq
from pyspark.ml.linalg import Vectors
from pyspark.sql import functions as F
from src.lsh_core import (collision_probability, choose_bands_and_rows, validate_features,
    signatures, buckets, candidate_pairs, feature_indices, verify_pairs, fit_lsh,
    all_pairs_similarity_join, approx_knn)
from src.member2_workflow import (RunGuard, ResourceLimit, write_frame, read_frame,
    exact_reference, tie_aware_recovery, enforce_occurrences, choose_winner,
    proportional_select)


def tiny_checks(spark,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    checks=[]
    def expect_error(call,error=ValueError):
        try:call()
        except error:return
        raise AssertionError('Expected exception not raised')
    assert collision_probability(0,5,4)==0 and collision_probability(1,5,4)==1
    for args in [(float('nan'),5,4),(.8,0,4),(.8,True,4),(.8,2.5,4)]:
        expect_error(lambda args=args:collision_probability(*args))
    expect_error(lambda:choose_bands_and_rows(.8,max_hashes=2.5))
    assert np.prod(choose_bands_and_rows(.8,max_hashes=20))<=20
    checks.append('probability and parameter validation')
    metadata=spark.createDataFrame([('a','x','4'),('b','x','3'),('c','x','2'),('d','x','1'),('e','y','2'),('f','y','1')],['id','stratum','sample_rank'])
    selected=proportional_select(metadata,'stratum',3)
    assert {r.id for r in selected.collect()}=={'c','d','f'}
    checks.append('deterministic largest-remainder selection')
    hand=spark.createDataFrame([('a',[1,2,3,4]),('b',[1,9,3,4]),('c',[1,8,7,6])],'id string, signature array<long>')
    assert {(x.id_a,x.id_b) for x in candidate_pairs(buckets(hand,2,2)).collect()}=={('a','b')}
    assert candidate_pairs(buckets(hand,4,1)).count()==3
    assert candidate_pairs(buckets(hand,1,4)).count()==0
    checks.append('OR, AND, AND+OR, self-pairs and deduplication')
    values={'a':[1,2,3,4],'b':[1,2,3,4,5],'c':[7,8],'d':[1,2,3,4]}
    df=spark.createDataFrame([(k,Vectors.sparse(10,v,[1.]*len(v))) for k,v in values.items()],['id','features'])
    assert validate_features(df)==10
    expect_error(lambda:validate_features(df.union(df)))
    empty=spark.createDataFrame([('z',Vectors.sparse(10,[],[]))],['id','features'])
    expect_error(lambda:validate_features(empty))
    config=SimpleNamespace(bands=20,rows_per_band=1,seed=42,lsh_family='minhash',similarity_threshold=.8,query_id='a',neighbors_k=5)
    model=fit_lsh(df,config);_,sig=signatures(df,20,42);_,sig2=signatures(df,20,42)
    assert sorted(sig.collect())==sorted(sig2.collect())
    pairs=candidate_pairs(buckets(sig,20,1))
    builtin=model.approxSimilarityJoin(df,df,1.000001).filter('datasetA.id < datasetB.id')
    assert {(r.id_a,r.id_b) for r in pairs.collect()}=={(r.datasetA.id,r.datasetB.id) for r in builtin.collect()}
    final=all_pairs_similarity_join(model,df,config)
    assert {(r.id_a,r.id_b) for r in final.collect()}=={('a','b'),('a','d'),('b','d')}
    checks.append('model fitting, reproducibility, Spark OR parity and inclusive threshold')
    write_frame(final,root/'roundtrip')
    assert read_frame(spark,root/'roundtrip').count()==3
    with RunGuard(spark,root,60) as guard:
        reference=exact_reference(df,root/'oracle',.8,[(20,1),(5,4),(1,20)],guard,block_size=2)
    ground=pq.read_table(root/'oracle/ground_truth.parquet').to_pylist()
    expected={}
    for a,b in itertools.combinations(sorted(values),2):
        s=len(set(values[a])&set(values[b]))/len(set(values[a])|set(values[b]))
        if s>=.8:expected[(a,b)]=s
    assert {(r['id_a'],r['id_b']):r['similarity'] for r in ground}==expected
    assert reference['pairs_examined']==6 and sum(reference['histogram'])==6
    checks.append('blocked exact reference and output round-trip')
    result=approx_knn(model,df,config).collect()
    assert len(result)<5 and all(r.id!='a' for r in result)
    assert sorted(r.rank for r in result)==list(range(1,len(result)+1))
    config.query_id='missing';expect_error(lambda:approx_knn(model,df,config))
    config.query_id='a';config.neighbors_k=0;expect_error(lambda:approx_knn(model,df,config))
    config.neighbors_k=5
    assert approx_knn(model,df.filter("id='a'"),config).count()==0
    assert tie_aware_recovery(np.array([np.inf,.1,.2,.2,.8]),[1,3],2)==1
    assert tie_aware_recovery(np.array([np.inf,.1,.2,.2,.8]),[2,3],2)==.5
    checks.append('k-NN query handling, self-exclusion, insufficient results and tie credit')
    expect_error(lambda:enforce_occurrences({'occurrences':51},50),ResourceLimit)
    expect_error(lambda:RunGuard(None,root,seconds=-1).__enter__(),ResourceLimit)
    expect_error(lambda:RunGuard(None,root,output_gib=0).__enter__(),ResourceLimit)
    assert choose_winner([],[(5,4)],[42,43,44]) is None
    checks.append('timeout, output and bucket limits; no unsupported winner')
    return checks
