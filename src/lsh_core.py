"""Member 2 algorithms, embedded verbatim in the standalone notebook."""
import math
import warnings
from numbers import Integral
from pyspark.ml.feature import MinHashLSH
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F, Window
from pyspark.sql.types import ArrayType, IntegerType, BooleanType


def positive_integer(value, name):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<=0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def validate_threshold(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError('Similarity threshold must be finite and in [0,1]')
    return float(value)


def collision_probability(similarity,bands,rows):
    s=validate_threshold(similarity)
    b,r=positive_integer(bands,'bands'),positive_integer(rows,'rows')
    return 1-(1-s**r)**b


def choose_bands_and_rows(threshold,target_probability=.5,max_hashes=64):
    """Theoretical suggestion only; does not certify measured recall."""
    threshold,target_probability=validate_threshold(threshold),validate_threshold(target_probability)
    if not 0<threshold<1 or not 0<target_probability<1:
        raise ValueError('Threshold and target must be strictly between zero and one')
    maximum=positive_integer(max_hashes,'max_hashes')
    return min(((b,r) for b in range(1,maximum+1) for r in range(1,maximum//b+1)),
               key=lambda p:(abs(collision_probability(threshold,*p)-target_probability),p[0]*p[1],p))


def band_settings(config):
    b=getattr(config,'bands',None)
    if b is None:
        b=config.num_hash_tables  # legacy config alias, not Spark's hash count
    return positive_integer(b,'bands'),positive_integer(config.rows_per_band,'rows_per_band')


def fit_lsh(df,config):
    if config.lsh_family!='minhash':
        raise ValueError('This engine implements MinHash/Jaccard only')
    b,r=band_settings(config)
    return MinHashLSH(inputCol='features',outputCol='hashes',numHashTables=b*r,seed=int(config.seed)).fit(df)


def signature_frame(model,features):
    transformed=model.transform(features.drop('hashes','signature'))
    return transformed.select('id',F.array(*[
        vector_to_array(F.col('hashes')[i])[0].cast('long')
        for i in range(model.getNumHashTables())]).alias('signature'))


def signatures(features,hashes=20,seed=42):
    model=MinHashLSH(inputCol='features',outputCol='hashes',
                     numHashTables=positive_integer(hashes,'hashes'),seed=int(seed)).fit(features)
    return model,signature_frame(model,features)


def buckets(hashed,bands,rows):
    b,r=positive_integer(bands,'bands'),positive_integer(rows,'rows')
    return hashed.select('id',F.explode(F.array(*[
        F.struct(F.lit(i).alias('band'),F.slice('signature',i*r+1,r).alias('key'))
        for i in range(b)])).alias('bucket'))


def candidate_pairs(bucket_rows):
    a,b=bucket_rows.alias('a'),bucket_rows.alias('b')
    return a.join(b,(F.col('a.bucket')==F.col('b.bucket')) & (F.col('a.id')<F.col('b.id'))).select(
        F.col('a.id').alias('id_a'),F.col('b.id').alias('id_b')).distinct()


def feature_indices(features):
    @F.udf(ArrayType(IntegerType(),containsNull=False))
    def indices(v):
        if hasattr(v,'indices'):
            return [int(i) for i,x in zip(v.indices,v.values) if x!=0]
        return [i for i,x in enumerate(v) if x!=0]
    return features.select('id',indices('features').alias('indices'))


def validate_features(features,expected_dimension=None):
    if features.filter(F.col('id').isNull()).limit(1).count():
        raise ValueError('Null document ID')
    if features.groupBy('id').count().filter('count > 1').limit(1).count():
        raise ValueError('Duplicate document ID')
    dimension=expected_dimension
    if dimension is None:
        one=features.select('features').take(1)
        if not one or one[0].features is None:raise ValueError('Empty corpus or null vector')
        dimension=one[0].features.size
    @F.udf(BooleanType())
    def valid(v):
        if v is None or v.size!=dimension:return False
        values=v.values if hasattr(v,'indices') else v
        return any(x==1 for x in values) and all(x in (0,1) for x in values)
    if features.filter(~valid('features')).limit(1).count():
        raise ValueError('Vectors must be nonempty binary sets with consistent dimensions')
    return dimension


def verify_pairs(pairs,indices):
    a=indices.select(F.col('id').alias('id_a'),F.col('indices').alias('a'))
    b=indices.select(F.col('id').alias('id_b'),F.col('indices').alias('b'))
    return pairs.join(a,'id_a').join(b,'id_b').select('id_a','id_b',
        (F.size(F.array_intersect('a','b'))/F.size(F.array_union('a','b'))).alias('similarity')
        ).withColumn('distance',1-F.col('similarity'))


def similarity_to_distance(similarity,family='minhash'):
    if family!='minhash':raise ValueError('Only MinHash/Jaccard is supported')
    return 1-validate_threshold(similarity)


def all_pairs_similarity_join(model,df,config):
    b,r=band_settings(config)
    if model.getNumHashTables()!=b*r:raise ValueError('Model signature length does not equal bands * rows')
    threshold=validate_threshold(config.similarity_threshold)
    candidates=candidate_pairs(buckets(signature_frame(model,df),b,r))
    return verify_pairs(candidates,feature_indices(df)).filter(F.col('similarity')>=threshold)


def approx_knn(model,df,config):
    """Spark OR-based ANN, independent of custom pair-search banding."""
    k=positive_integer(config.neighbors_k,'neighbors_k')
    query=df.filter(F.col('id')==str(config.query_id)).select('features').take(2)
    if len(query)!=1:raise ValueError('Query ID must identify exactly one document')
    eligible=df.filter(F.col('id')!=str(config.query_id)).drop('hashes','signature')
    if not eligible.limit(1).count():
        warnings.warn('No other documents are available')
        return df.sparkSession.createDataFrame([], 'query_id string, id string, rank int, distance double, similarity double')
    result=model.approxNearestNeighbors(eligible,query[0].features,k,distCol='distance')
    count=result.count()
    if count<k:warnings.warn(f'Only {count} of {k} requested OR-bucket neighbors were available')
    return result.select('id','distance').withColumn('query_id',F.lit(str(config.query_id))).withColumn(
        'similarity',1-F.col('distance')).withColumn('rank',F.row_number().over(
        Window.orderBy('distance','id'))).select('query_id','id','rank','distance','similarity')
