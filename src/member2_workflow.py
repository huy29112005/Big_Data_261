"""Kaggle workflow, embedded with lsh_core by scripts/build_member2_notebook.py."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import uuid

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F, Window
from src.lsh_core import (positive_integer, validate_threshold, collision_probability,
    choose_bands_and_rows, signatures, signature_frame, buckets, candidate_pairs,
    feature_indices, verify_pairs, validate_features, fit_lsh, approx_knn)


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
    tmp.replace(path)


def parquet_files(path):
    path=Path(path)
    files=sorted(path.rglob('*.parquet')) if path.is_dir() else [path]
    if not files or any(not p.is_file() for p in files):raise ValueError(f'No Parquet files: {path}')
    return files


def read_frame(spark,path):
    return spark.read.parquet(*[str(p.resolve()) for p in parquet_files(path)])


def write_frame(frame,path):
    """Native Spark writes on Kaggle; bounded Arrow fallback for Windows tests."""
    path=Path(path)
    if path.exists():raise FileExistsError(f'Output already exists: {path}; use a new run directory')
    if os.name!='nt':
        frame.write.mode('errorifexists').parquet(str(path.resolve()))
        return
    # No winutils dependency in local tiny tests; preserve VectorUDT metadata.
    mapping={'string':pa.string(),'int':pa.int32(),'bigint':pa.int64(),
             'double':pa.float64(),'float':pa.float32(),'boolean':pa.bool_()}
    vector_type=pa.struct([('type',pa.int8()),('size',pa.int32()),('indices',pa.list_(pa.int32())),('values',pa.list_(pa.float64()))])
    def arrow_type(dtype):
        if dtype.typeName()=='vectorudt':return vector_type
        if dtype.typeName()=='array':return pa.list_(arrow_type(dtype.elementType))
        return mapping[dtype.simpleString()]
    schema=pa.schema([(f.name,arrow_type(f.dataType)) for f in frame.schema.fields],metadata={
        b'org.apache.spark.sql.parquet.row.metadata':frame.schema.json().encode(),
        b'org.apache.spark.version':frame.sparkSession.version.encode()})
    vector_columns=[f.name for f in frame.schema.fields if f.dataType.typeName()=='vectorudt']
    path.mkdir(parents=True)
    with pq.ParquetWriter(path/'part-00000.parquet',schema) as writer:
        batch=[]
        for row in frame.toLocalIterator():
            value=row.asDict()
            for name in vector_columns:
                v=value[name]
                value[name]=({'type':0,'size':v.size,'indices':v.indices.tolist(),'values':v.values.tolist()}
                             if hasattr(v,'indices') else {'type':1,'size':None,'indices':None,'values':list(v)})
            batch.append(value)
            if len(batch)>=10000:
                writer.write_table(pa.Table.from_pylist(batch,schema=schema));batch.clear()
        if batch:writer.write_table(pa.Table.from_pylist(batch,schema=schema))


class ResourceLimit(RuntimeError):pass


class RunGuard:
    """Watch active Spark jobs AND Python oracle loops; retain partial output."""
    def __init__(self,spark,root,seconds=2700,output_gib=18,min_free_gib=1):
        self.spark,self.root,self.seconds=spark,Path(root),seconds
        working=Path('/kaggle/working')
        self.budget_root=working if self.root.resolve().is_relative_to(working.resolve()) else self.root
        self.max_bytes=int(output_gib*2**30);self.min_free=int(min_free_gib*2**30)
        self.reason=None;self.peak_rss=0;self.done=threading.Event();self.group=str(uuid.uuid4())

    def check(self):
        if self.reason:raise ResourceLimit(self.reason)
        if time.monotonic()-self.start>self.seconds:self.reason='timeout'
        if self.reason:raise ResourceLimit(self.reason)

    def poll(self):
        try:
            self.peak_rss=max(self.peak_rss,psutil.Process().memory_info().rss)
            if time.monotonic()-self.start>self.seconds:self.reason='timeout'
            total=sum(p.stat().st_size for p in self.budget_root.rglob('*') if p.is_file())
            if total>self.max_bytes:self.reason='output_budget_exceeded'
            if shutil.disk_usage(self.root).free<self.min_free:self.reason='disk_space_low'
            if self.reason and self.spark is not None:self.spark.sparkContext.cancelJobGroup(self.group)
        except FileNotFoundError:pass  # atomic write/rename during monitoring

    def __enter__(self):
        self.root.mkdir(parents=True,exist_ok=True);self.start=time.monotonic()
        if self.spark is not None:self.spark.sparkContext.setJobGroup(self.group,self.group,interruptOnCancel=True)
        self.poll();self.check()
        def monitor():
            while not self.done.wait(1):
                try:self.poll()
                except Exception as exc:
                    self.reason=f'resource_monitor_failed: {exc}'
                    if self.spark is not None:
                        try:self.spark.sparkContext.cancelJobGroup(self.group)
                        except Exception:pass
        self.thread=threading.Thread(target=monitor,daemon=True);self.thread.start()
        return self

    def __exit__(self,*exc):
        self.done.set();self.thread.join(timeout=2)
        if self.spark is not None:
            self.spark.sparkContext.setLocalProperty('spark.jobGroup.id',None)
        if exc[0] is None:
            self.poll();self.check()


def discover_input(override=None,root='/kaggle/input'):
    if override:
        result=Path(override);parquet_files(result);return result
    options=sorted(p for p in Path(root).rglob('arxiv_full_k3') if p.is_dir() and list(p.glob('*.parquet')))
    if len(options)!=1:
        raise ValueError(f'Set INPUT_DIR explicitly; found {len(options)} candidates: {[str(p) for p in options]}')
    return options[0]


def start_spark(output):
    available=psutil.virtual_memory().available/2**30
    if available<6:raise ResourceLimit('At least 6 GiB available RAM is required')
    heap=max(2,min(8,int(available*.4)))
    cores=min(4,os.cpu_count() or 1)
    os.environ['PYSPARK_PYTHON']=sys.executable
    temp=Path(tempfile.gettempdir())/('member2-spark-'+uuid.uuid4().hex[:8]);temp.mkdir()
    spark=(SparkSession.builder.master(f'local[{cores}]').appName('Member2-Kaggle')
           .config('spark.driver.memory',f'{heap}g').config('spark.sql.shuffle.partitions','16')
           .config('spark.local.dir',str(temp)).config('spark.ui.showConsoleProgress','false').getOrCreate())
    spark.sparkContext.setLogLevel('WARN')
    write_json(Path(output)/'environment.json',{'python':sys.version,'spark':spark.version,
        'packages':{p:importlib.metadata.version(p) for p in ['pyspark','numpy','scipy','pandas','pyarrow','psutil','matplotlib']},
        'cores':cores,'requested_driver_heap_gib':heap,'available_ram_gib':available,
        'spark_temp':str(temp),'platform':sys.platform,'master':spark.sparkContext.master})
    return spark


def load_corpus(spark,path,expected_dimension=262144):
    files=parquet_files(path);schema=pq.ParquetFile(files[0]).schema_arrow
    if any(not pq.ParquetFile(p).schema_arrow.equals(schema) for p in files):raise ValueError('Parquet schemas differ')
    corpus=read_frame(spark,path).withColumn('id',F.col('id').cast('string'))
    # Member 1's repository writer and Kaggle writer use different rate names.
    if 'dup_drop_rate' not in corpus.columns and 'drop_rate' in corpus.columns:
        corpus=corpus.withColumnRenamed('drop_rate','dup_drop_rate')
    required={'id','features','primary_category','n_shingles','is_synthetic','source_id','dup_drop_rate'}
    if not required.issubset(corpus.columns):raise ValueError(f'Missing columns: {required-set(corpus.columns)}')
    validate_features(corpus,expected_dimension)
    if corpus.filter(F.col('n_shingles').isNull() | (F.col('n_shingles')<=0)).limit(1).count():
        raise ValueError('Invalid shingle counts')
    synth=corpus.filter('is_synthetic = true')
    if synth.filter(F.col('source_id').isNull() | (F.col('source_id')==F.col('id')) |
                    F.col('dup_drop_rate').isNull() | ~F.col('dup_drop_rate').between(0,.3)).limit(1).count():
        raise ValueError('Invalid synthetic metadata')
    originals=corpus.filter('is_synthetic = false').select(F.col('id').alias('source_id'))
    if synth.join(originals,'source_id','left_anti').limit(1).count():raise ValueError('Synthetic source is missing or not original')
    return corpus


def proportional_select(metadata,stratum,count):
    counts=metadata.groupBy(stratum).count().orderBy(stratum).collect()  # only small stratum statistics
    total=sum(x['count'] for x in counts)
    if count>total or count<0:raise ValueError('Requested sample exceeds population')
    # Integer arithmetic avoids fractional-rounding drift.
    quotas={x[stratum]:x['count']*count//total for x in counts}
    order=sorted(counts,key=lambda x:(-(x['count']*count%total),x[stratum]))
    for x in order[:count-sum(quotas.values())]:quotas[x[stratum]]+=1
    qdf=metadata.sparkSession.createDataFrame(list(quotas.items()),f'{stratum} string, quota long')
    window=Window.partitionBy(stratum).orderBy('sample_rank','id')
    return metadata.join(F.broadcast(qdf),stratum).withColumn('_position',F.row_number().over(window)).filter(
        F.col('_position')<=F.col('quota')).drop('quota','_position')


def prepare_subset(corpus,output,size=20000,seed=42):
    size=positive_integer(size,'size')
    if size%20 or size>20000:raise ValueError('Subset size must be a multiple of 20 and at most 20,000')
    output=Path(output);started=time.perf_counter()
    q=corpus.approxQuantile('n_shingles',[.33,.67],0.0)
    metadata=(corpus.select('id','primary_category','n_shingles','is_synthetic','source_id','dup_drop_rate')
        .fillna({'primary_category':'(missing)'})
        .withColumn('sample_rank',F.sha2(F.concat_ws(':','id',F.lit(str(seed))),256))
        .withColumn('length_bin',F.when(F.col('n_shingles')<q[0],0).when(F.col('n_shingles')<q[1],1).otherwise(2))
        .withColumn('stratum',F.concat_ws(':','primary_category','length_bin'))).persist(StorageLevel.DISK_ONLY)
    cached=[]
    try:
        core=proportional_select(metadata,'stratum',size*9//10).select('id').persist(StorageLevel.DISK_ONLY);cached.append(core);core.count()
        synth=(metadata.filter('is_synthetic = true').withColumn('drop_bin',F.when(F.col('dup_drop_rate')<.1,0)
              .when(F.col('dup_drop_rate')<.2,1).otherwise(2)).withColumn('pair_stratum',F.concat_ws(':','primary_category','drop_bin')))
        chosen=proportional_select(synth,'pair_stratum',size//20).select('id','source_id','dup_drop_rate').persist(StorageLevel.DISK_ONLY);cached.append(chosen);chosen.count()
        endpoints=chosen.select('id').union(chosen.select(F.col('source_id').alias('id'))).distinct()
        selected=core.union(endpoints).distinct().persist(StorageLevel.DISK_ONLY);cached.append(selected)
        fill_n=size-selected.count()
        filler=metadata.join(selected,'id','left_anti').orderBy('sample_rank','id').limit(fill_n).select('id')
        members=(selected.union(filler).join(metadata,'id')
            .join(core.withColumn('is_core',F.lit(True)),'id','left')
            .join(endpoints.withColumn('is_pair_endpoint',F.lit(True)),'id','left')
            .fillna(False,subset=['is_core','is_pair_endpoint'])
            .withColumn('is_filler',~F.col('is_core') & ~F.col('is_pair_endpoint'))).persist(StorageLevel.DISK_ONLY);cached.append(members)
        if members.count()!=size:raise AssertionError('Incorrect sample size')
        subset=corpus.join(members.select('id'),'id','inner')
        write_frame(subset,output/'subset')
        write_frame(members,output/'membership')
        known=chosen.select(F.least('id','source_id').alias('id_a'),F.greatest('id','source_id').alias('id_b'),'dup_drop_rate')
        write_frame(known,output/'known_pairs')
        local_members=members.toPandas().sort_values('id')  # bounded to <=20k metadata rows
        local_members.to_csv(output/'membership.csv',index=False)
        def shares(df):
            rows=df.groupBy('primary_category').count().collect();total=sum(r['count'] for r in rows)
            return {r['primary_category']:r['count']/total for r in rows}
        def fraction(df):return float(df.agg(F.avg(F.col('is_synthetic').cast('double'))).first()[0])
        stats={'size':size,'core_size':size*9//10,'known_pairs':size//20,'seed':seed,'rank_method':'sha256(id:seed)',
            'length_boundaries':q,'source_rows':metadata.count(),'sampling_seconds':time.perf_counter()-started,
            'category_shares':{'corpus':shares(metadata),'core':shares(metadata.join(core,'id'))},
            'shingle_quantiles':{'corpus':metadata.approxQuantile('n_shingles',[0.0,.33,.5,.67,.95,1.0],0.0),
                                'core':metadata.join(core,'id').approxQuantile('n_shingles',[0.0,.33,.5,.67,.95,1.0],0.0)},
            'synthetic_fraction':{'corpus':fraction(metadata),'core':fraction(metadata.join(core,'id'))},
            'selected_ids_sha256':hashlib.sha256('\n'.join(local_members.id).encode()).hexdigest()}
        write_json(output/'sampling.json',stats)
        return read_frame(corpus.sparkSession,output/'subset'),local_members
    finally:
        for frame in reversed(cached):frame.unpersist()
        metadata.unpersist()


def sparse_subset(features,max_rows=20000):
    """Bounded audit input only. Never called on the full corpus."""
    rows=feature_indices(features).orderBy('id').take(max_rows+1)
    if len(rows)>max_rows:raise ValueError('Exact audit is restricted to the bounded subset')
    ids=[r.id for r in rows];indices=[r.indices for r in rows]
    lengths=np.array([len(x) for x in indices],dtype=np.int64)
    if not len(ids) or np.any(lengths==0):raise ValueError('Empty audit data')
    matrix=sparse.csr_matrix((np.ones(int(lengths.sum()),dtype=np.int32),
           np.concatenate(indices),np.r_[0,np.cumsum(lengths)]),shape=(len(ids),max(max(x) for x in indices)+1))
    return ids,matrix,lengths


def exact_reference(features,output,threshold,configs,guard,block_size=128):
    """Every upper-triangle pair; only positives and aggregates are persisted."""
    threshold=validate_threshold(threshold);positive_integer(block_size,'block_size')
    started=time.perf_counter();ids,matrix,lengths=sparse_subset(features)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    schema=pa.schema([('id_a',pa.string()),('id_b',pa.string()),('similarity',pa.float64()),('distance',pa.float64())])
    hist=np.zeros(10,dtype=np.int64);theory={f'{b},{r}':np.zeros(10) for b,r in configs}
    examined=positives=0
    with pq.ParquetWriter(output/'ground_truth.parquet',schema) as writer:
        for offset in range(0,len(ids),block_size):
            guard.check()
            intersections=(matrix[offset:offset+block_size] @ matrix.T).toarray()
            for local in range(len(intersections)):
                i=offset+local;inter=intersections[local,i+1:]
                sim=inter/(lengths[i]+lengths[i+1:]-inter)
                bins=np.minimum((sim*10).astype(np.int32),9)
                hist+=np.bincount(bins,minlength=10);examined+=len(sim)
                for b,r in configs:
                    theory[f'{b},{r}']+=np.bincount(bins,weights=1-(1-sim**r)**b,minlength=10)
                loc=np.flatnonzero(sim>=threshold)
                if len(loc):
                    writer.write_table(pa.Table.from_pydict({'id_a':[ids[i]]*len(loc),
                       'id_b':[ids[i+1+int(j)] for j in loc], 'similarity':sim[loc], 'distance':1-sim[loc]},schema=schema))
                    positives+=len(loc)
            if offset%1024==0:print(f'Exact audit: {min(offset+block_size,len(ids)):,}/{len(ids):,} rows',flush=True)
    assert examined==len(ids)*(len(ids)-1)//2
    summary={'documents':len(ids),'pairs_examined':examined,'positive_pairs':positives,'threshold':threshold,
       'histogram':hist.tolist(),'theoretical_probability_sums':{k:v.tolist() for k,v in theory.items()},
       'seconds':time.perf_counter()-started,'peak_python_rss_bytes':guard.peak_rss,
       'method':'Blocked exact SciPy audit on all subset pairs; not a Spark speedup baseline'}
    write_json(output/'summary.json',summary)
    return summary


def measured_recall(hits,total):
    if not total:return {'hits':hits,'denominator':total,'recall':None,'wilson95':None}
    p=hits/total;z=1.95996398454
    center=(p+z*z/(2*total))/(1+z*z/total)
    half=z*np.sqrt(p*(1-p)/total+z*z/(4*total**2))/(1+z*z/total)
    return {'hits':hits,'denominator':total,'recall':p,'wilson95':[max(0.,center-half),min(1.,center+half)]}


def choose_winner(results,configs,seeds):
    eligible=[]
    for b,r in configs:
        runs=[x for x in results if (x['bands'],x['rows'])==(b,r)]
        if len(runs)!=len(seeds) or {x['seed'] for x in runs}!=set(seeds):continue
        if not all(x['status']=='complete' and x['precision_check'] and
           all(x[k]['denominator']>=100 and x[k]['recall'] is not None and x[k]['recall']>=.95
               for k in ['exact_recall','known_recall']) for x in runs):continue
        eligible.append((float(np.median([x['search_with_hash_seconds'] for x in runs])),
                         float(np.median([x['candidates'] for x in runs])),
                         -min(x[k]['recall'] for x in runs for k in ['exact_recall','known_recall']),(b,r)))
    return list(min(eligible)[3]) if eligible else None


def bucket_statistics(frame):
    return frame.groupBy('bucket').count().agg(F.count('*').alias('buckets'),F.max('count').alias('max_bucket'),
        F.sum(F.col('count').cast('long')*(F.col('count')-1)/2).alias('occurrences')).first().asDict()


def enforce_occurrences(stats,limit):
    if (stats.get('occurrences') or 0)>limit:
        raise ResourceLimit(f"bucket_occurrences_exceeded: {stats['occurrences']} > {limit}")


def benchmark_subset(features,members,output,configs,seeds,threshold=.8,max_occurrences=50000000,timeout=2700):
    output=Path(output);spark=features.sparkSession
    validate_threshold(threshold)
    if len(set(seeds))!=len(seeds):raise ValueError('Duplicate hash seeds')
    if any(positive_integer(b,'bands')*positive_integer(r,'rows')!=20 for b,r in configs):raise ValueError('K must equal 20')
    oracle_summary=json.loads((output/'exact/summary.json').read_text())
    if oracle_summary['threshold']!=threshold:raise ValueError('Oracle threshold mismatch')
    truth=read_frame(spark,output/'exact/ground_truth.parquet').select('id_a','id_b').persist(StorageLevel.DISK_ONLY)
    known=read_frame(spark,output/'known_pairs').select('id_a','id_b')
    fi=feature_indices(features).persist(StorageLevel.DISK_ONLY);fi.count()
    known_scored=verify_pairs(known,fi).persist(StorageLevel.DISK_ONLY)
    known_truth=known_scored.filter(F.col('similarity')>=threshold).select('id_a','id_b')
    relevant=truth.count();known_relevant=known_truth.count();known_total=known.count()
    originals=features.filter('is_synthetic = false').select('id') if 'is_synthetic' in features.columns else None
    original_positive=None
    if originals is not None:
        original_positive=truth.join(originals.withColumnRenamed('id','id_a'),'id_a').join(originals.withColumnRenamed('id','id_b'),'id_b').count()
    overlap=truth.join(known,['id_a','id_b']).count()
    write_json(output/'ground_truth_evidence.json',{'all_subset_positives':relevant,'known_positives':known_relevant,
        'overlap':overlap,'positive_pairs_outside_selected_known_pairs':relevant-overlap,
        'original_to_original_positive_pairs':original_positive})
    results=[];n=features.count();core=spark.createDataFrame([(str(x),) for x in members.loc[members.is_core,'id']], 'id string')
    try:
        for seed_index,seed in enumerate(seeds):
            hashed=None
            try:
                with RunGuard(spark,output,timeout) as guard:
                    t=time.perf_counter();_,hashed=signatures(features,20,seed)
                    hashed=hashed.persist(StorageLevel.DISK_ONLY);hashed.count();hash_seconds=time.perf_counter()-t
            except Exception as exc:
                for b,r in configs:results.append({'seed':seed,'bands':b,'rows':r,'status':'failed_hashing','error':str(exc)})
                write_json(output/'results.json',results)
                if hashed is not None:hashed.unpersist()
                continue
            order=configs[seed_index%len(configs):]+configs[:seed_index%len(configs)]
            for b,r in order:
                record={'seed':seed,'bands':b,'rows':r,'status':'running','hash_seconds':hash_seconds}
                results.append(record);write_json(output/'results.json',results)
                bucket=candidates=scored=None;started=time.perf_counter()
                try:
                    with RunGuard(spark,output,timeout) as guard:
                        bucket=buckets(hashed,b,r).persist(StorageLevel.DISK_ONLY)
                        stats=bucket_statistics(bucket);record.update(stats);enforce_occurrences(stats,max_occurrences);guard.check()
                        candidates=candidate_pairs(bucket).persist(StorageLevel.DISK_ONLY)
                        record['candidates']=candidates.count();guard.check()
                        scored=verify_pairs(candidates,fi).persist(StorageLevel.DISK_ONLY);scored.count();guard.check()
                        record['search_seconds']=time.perf_counter()-started
                        record['search_with_hash_seconds']=hash_seconds+record['search_seconds']
                        final=scored.filter(F.col('similarity')>=threshold)
                        record['final_pairs']=final.count()
                        hits=final.join(truth,['id_a','id_b']).count()
                        record['precision_check']=hits==record['final_pairs']
                        record['precision']=hits/record['final_pairs'] if record['final_pairs'] else None
                        record['exact_recall']=measured_recall(hits,relevant)
                        record['known_recall']=measured_recall(final.join(known_truth,['id_a','id_b']).count(),known_relevant)
                        record['synthetic_recovery']=measured_recall(final.join(known,['id_a','id_b']).count(),known_total)
                        record['known_candidate_recovery']=measured_recall(candidates.join(known,['id_a','id_b']).count(),known_total)
                        record['candidate_reduction']=1-record['candidates']/(n*(n-1)/2)
                        core_scored=scored.join(F.broadcast(core.withColumnRenamed('id','id_a')),'id_a').join(F.broadcast(core.withColumnRenamed('id','id_b')),'id_b')
                        record['core_candidates']=core_scored.count();record['core_final_pairs']=core_scored.filter(F.col('similarity')>=threshold).count()
                        bins={x['bin']:x['count'] for x in scored.withColumn('bin',F.least(F.floor(F.col('similarity')*10).cast('int'),F.lit(9))).groupBy('bin').count().collect()}
                        record['collision_bins']=[{'lower':i/10,'upper':(i+1)/10,'pairs':population,
                            'empirical':bins.get(i,0)/population,'theoretical':oracle_summary['theoretical_probability_sums'][f'{b},{r}'][i]/population}
                            for i,population in enumerate(oracle_summary['histogram']) if population]
                        guard.check();t=time.perf_counter();folder=output/f'runs/seed{seed}_b{b}_r{r}'
                        write_frame(candidates,folder/'candidates');guard.check()
                        write_frame(final,folder/'matches');guard.check()
                        record['export_seconds']=time.perf_counter()-t
                    record['status']='complete'
                except Exception as exc:
                    record['status']='resource_limited' if isinstance(exc,ResourceLimit) or (guard and guard.reason) else 'failed'
                    record['error']=str(exc);record['limit_reason']=guard.reason if guard else None
                finally:
                    record['total_seconds']=time.perf_counter()-started
                    record['peak_python_rss_bytes']=guard.peak_rss if guard else None
                    for frame in [scored,candidates,bucket]:
                        if frame is not None:frame.unpersist()
                    write_json(output/'results.json',results)
                    print(f"seed={seed}, b={b}, r={r}: {record['status']}",flush=True)
            hashed.unpersist()
    finally:
        truth.unpersist();fi.unpersist();known_scored.unpersist()
    winner=choose_winner(results,configs,seeds)
    write_json(output/'selection.json',{'configuration':winner,'threshold':threshold,'hash_seeds':seeds,
        'rule':'Every seed: >=95% exact and known threshold recall, each denominator >=100, exact precision, completion',
        'reason':'Fastest eligible median search+hash time' if winner else 'No configuration passed every gate',
        'scope':'Entire saved subset; not a guarantee of full-corpus recall'})
    return results,winner


def tie_aware_recovery(exact_distances,returned_indices,k):
    """Full credit for any correct boundary ties, not for missing closer items."""
    finite=np.flatnonzero(np.isfinite(exact_distances));target=min(k,len(finite))
    if not target:return None
    cutoff=np.partition(exact_distances[finite],target-1)[target-1]
    strict=set(np.flatnonzero(exact_distances<cutoff));boundary=set(np.flatnonzero(exact_distances==cutoff))
    found=set(returned_indices)
    return (len(found & strict)+min(target-len(strict),len(found & boundary)))/target


def knn_demo(features,members,output,k=5,seed=42):
    output=Path(output);ids,matrix,lengths=sparse_subset(features);positions={x:i for i,x in enumerate(ids)}
    ranked=members.sort_values(['sample_rank','id'])
    queries=list(ranked.loc[ranked.is_core,'id'].head(5))
    queries+=list(ranked.loc[ranked.is_pair_endpoint & ranked.is_synthetic,'id'].head(5))
    queries=list(dict.fromkeys(queries))
    for q in ranked.id:
        if len(queries)>=min(10,len(ids)):break
        if q not in queries:queries.append(q)
    model,_=signatures(features,20,seed);results=[];neighbor_rows=[]
    for query in queries:
        t=time.perf_counter();i=positions[query]
        intersections=(matrix[i] @ matrix.T).toarray()[0]
        distances=1-intersections/(lengths[i]+lengths-intersections);distances[i]=np.inf
        exact_seconds=time.perf_counter()-t
        config=SimpleNamespace(query_id=query,neighbors_k=k)
        t=time.perf_counter();neighbors=approx_knn(model,features,config).collect();elapsed=time.perf_counter()-t
        recovered=tie_aware_recovery(distances,[positions[r.id] for r in neighbors],k)
        results.append({'query_id':query,'requested':k,'returned':len(neighbors),'tie_aware_recall_at_k':recovered,
                        'approx_seconds':elapsed,'exact_seconds':exact_seconds,'method':'Spark OR-based ANN; no pair threshold'})
        for row in neighbors:
            if abs(row.distance-distances[positions[row.id]])>1e-12:raise AssertionError('Incorrect ANN distance')
            neighbor_rows.append(row.asDict())
    write_json(output/'knn_metrics.json',results)
    pd.DataFrame(results).to_csv(output/'knn_metrics.csv',index=False)
    pd.DataFrame(neighbor_rows,columns=['query_id','id','rank','distance','similarity']).to_csv(output/'knn_neighbors.csv',index=False)
    return pd.DataFrame(results)


def run_full_corpus(corpus,output,selection,enabled=False,seed=42,threshold=.8,k=5,
                    timeout=7200,max_occurrences=50000000):
    """One explicit run. No exhaustive oracle, alternate seed, or silent fallback."""
    if not enabled:
        print('Full-corpus run is disabled. Review selection, then set RUN_FULL=True.');return None
    if selection is None:raise ValueError('No eligible subset configuration; full run is disabled')
    output=Path(output);run_dir=output/'full_run'
    if run_dir.exists():raise FileExistsError('A full run already exists. Use a new output root for a deliberate new run.')
    run_dir.mkdir(parents=True)
    spark=corpus.sparkSession;previous=spark.conf.get('spark.sql.shuffle.partitions')
    spark.conf.set('spark.sql.shuffle.partitions','128')
    record={'status':'running','bands':selection[0],'rows':selection[1],'seed':seed,'threshold':threshold,
            'recall':None,'recall_note':'No exhaustive full-corpus ground truth'}
    write_json(run_dir/'status.json',record)
    cached=[];started=time.perf_counter();guard=None
    try:
        with RunGuard(spark,output,timeout) as guard:
            features=corpus.select('id','features').repartition(128).persist(StorageLevel.DISK_ONLY);cached.append(features)
            record['documents']=features.count();guard.check()
            t=time.perf_counter();model,hashed=signatures(features,selection[0]*selection[1],seed)
            hashed=hashed.persist(StorageLevel.DISK_ONLY);cached.append(hashed);hashed.count()
            record['hash_seconds']=time.perf_counter()-t;guard.check()
            t=time.perf_counter();bucket=buckets(hashed,*selection).persist(StorageLevel.DISK_ONLY);cached.append(bucket)
            stats=bucket_statistics(bucket);record.update(stats);write_json(run_dir/'status.json',record)
            enforce_occurrences(stats,max_occurrences);guard.check()
            candidates=candidate_pairs(bucket).persist(StorageLevel.DISK_ONLY);cached.append(candidates)
            record['candidates']=candidates.count();guard.check()
            indices=feature_indices(features).persist(StorageLevel.DISK_ONLY);cached.append(indices)
            final=verify_pairs(candidates,indices).filter(F.col('similarity')>=threshold).persist(StorageLevel.DISK_ONLY);cached.append(final)
            record['matches']=final.count();record['search_seconds']=time.perf_counter()-t;guard.check()
            t=time.perf_counter();write_frame(final,run_dir/'matches');guard.check()
            record['export_seconds']=time.perf_counter()-t
            # One deterministic source query; only one row is collected.
            query=features.orderBy('id').select('id').first().id
            t=time.perf_counter();neighbors=approx_knn(model,features,SimpleNamespace(query_id=query,neighbors_k=k))
            write_frame(neighbors,run_dir/'knn');record['knn_seconds']=time.perf_counter()-t
            record['query_id']=query;guard.check()
        record['status']='complete'
    except Exception as exc:
        record['status']='incomplete';record['error']=str(exc)
        record['limit_reason']=guard.reason if guard else None
    finally:
        record['total_seconds']=time.perf_counter()-started
        record['peak_python_rss_bytes']=guard.peak_rss if guard else None
        write_json(run_dir/'status.json',record)
        for frame in reversed(cached):frame.unpersist()
        spark.conf.set('spark.sql.shuffle.partitions',previous)
    return record


def render_report(output,results,configs,seeds,threshold):
    import matplotlib.pyplot as plt
    output=Path(output);complete=[r for r in results if r['status']=='complete'];rows=[]
    for record in results:
        flat={k:v for k,v in record.items() if not isinstance(v,(dict,list))}
        for metric in ['exact_recall','known_recall','synthetic_recovery','known_candidate_recovery']:
            for field in ['hits','denominator','recall']:
                flat[f'{metric}_{field}']=record.get(metric,{}).get(field)
        rows.append(flat)
    pd.DataFrame(rows).to_csv(output/'metrics.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(17,5));s=np.linspace(0,1,401)
    colors=plt.get_cmap('tab10')
    for index,(b,r) in enumerate(configs):
        color=colors(index);label=f'b={b}, r={r}';runs=[x for x in complete if (x['bands'],x['rows'])==(b,r)]
        axes[0].plot(s,1-(1-s**r)**b,color=color,label=label+' theory')
        if runs:
            bins=runs[0]['collision_bins']
            axes[0].scatter([(x['lower']+x['upper'])/2 for x in bins],[x['empirical'] for x in bins],color=color,marker='x',s=18)
            axes[1].scatter([x['search_with_hash_seconds'] for x in runs],[x['exact_recall']['recall'] for x in runs],color=color,label=label)
            axes[2].scatter([x['seed'] for x in runs],[x['candidates'] for x in runs],color=color,label=label)
    axes[0].axvline(threshold,color='gray',linestyle=':',label=f'threshold={threshold}')
    axes[1].axhline(.95,color='gray',linestyle=':');axes[2].set_yscale('symlog',linthresh=1);axes[2].set_xticks(seeds)
    for ax,title,x,y in zip(axes,['Collision probability','Entire-subset recall versus runtime','Unique candidates (log scale above 1)'],
        ['Actual Jaccard similarity','Hashing + search (seconds)','Hash seed'],['Candidate probability','Exact threshold recall','Pair count']):
        ax.set(title=title,xlabel=x,ylabel=y);ax.legend(fontsize=7)
    fig.suptitle('Kaggle measurements only; crosses = first-seed empirical bin rates; curves = ideal theory')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    oracle=json.loads((output/'exact/summary.json').read_text());selection=json.loads((output/'selection.json').read_text())
    evidence=json.loads((output/'ground_truth_evidence.json').read_text())
    pd.DataFrame([{'similarity_lower':i/10,'similarity_upper':(i+1)/10,'pair_population':n}
                  for i,n in enumerate(oracle['histogram'])]).to_csv(output/'collision_bin_populations.csv',index=False)
    summary=[]
    for b,r in configs:
        runs=[x for x in complete if (x['bands'],x['rows'])==(b,r)]
        summary.append({'bands':b,'rows':r,'completed_seeds':len(runs),
          'median_candidates':float(np.median([x['candidates'] for x in runs])) if runs else None,
          'median_search_hash_seconds':float(np.median([x['search_with_hash_seconds'] for x in runs])) if runs else None,
          'minimum_exact_recall':min((x['exact_recall']['recall'] for x in runs if x['exact_recall']['recall'] is not None),default=None)})
    pd.DataFrame(summary).to_csv(output/'strategy_summary.csv',index=False)
    text=['# Member 2 Kaggle results','',f"Selected configuration: {selection['configuration']}. {selection['reason']}.",
       f"Exact ground truth: {oracle['documents']:,} documents, {oracle['pairs_examined']:,} pairs examined, {oracle['positive_pairs']:,} qualifying pairs at Jaccard >= {threshold}.",
       f"Qualifying original-to-original pairs: {evidence['original_to_original_positive_pairs']}; selected synthetic-source overlap: {evidence['overlap']}.",'',
       '## Interpretation','AND within bands suppresses weak collisions; OR across bands gives similar pairs repeated chances. More collisions alone are not an objective.',
       'Selection requires every seed to complete with >=95% observed exact and known-pair threshold recall, >=100 relevant pairs in each measure, and exact precision checks.',
       'Higher candidate probability may improve recall but increases comparisons. Read the measured runtime/candidate/recall tradeoff together.',
       'Recall covers the entire saved enriched subset, not the full corpus. Membership and synthetic enrichment are documented in sampling.json.',
       'Wilson intervals are descriptive; pairs may share documents and are not independent. No confidence-bound guarantee is claimed.',
       '## Timing boundaries','Hashing and candidate search are timed through materializing Spark actions. Evaluation/export are separate; total wall time includes them.',
       'The blocked SciPy reference is an audit and is not used to claim Spark speedup.',
       '## Handoff','metrics.csv contains run status and recall denominators. results.json adds bucket diagnostics and collision bins. Ground truth and final matches are Parquet.',
       'k-NN uses Spark OR matching with 20 hashes and no similarity cutoff; its tie-aware top-five metric differs from pair recall.',
       'full_run/status.json records completion or an honest stop reason; no exhaustive full-corpus recall is claimed.','']
    for row in summary:text.append(str(row))
    (output/'report.md').write_text('\n\n'.join(text),encoding='utf8')
    return pd.DataFrame(summary)
