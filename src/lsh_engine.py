"""Member 2's public repository API and executable search stage.

M2-1 through M2-4 functions are implemented in ``lsh_core`` and exported here.
The notebook builder embeds that same source, so cloud and repository searches
share parameter selection, MinHash fitting, custom banding and Spark OR k-NN.
``run_lsh`` materializes these algorithms and writes the repository outputs.
Explicit band settings are never replaced by an automatic suggestion.
"""
from pathlib import Path
import time

from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession, functions as F

from src.config import PipelineConfig
from src.lsh_core import (
    collision_probability, choose_bands_and_rows, fit_lsh, similarity_to_distance,
    all_pairs_similarity_join, approx_knn, signatures, signature_frame, buckets,
    candidate_pairs, verify_pairs, validate_features, feature_indices,
    band_settings, validate_threshold,
)

__all__ = [
    'collision_probability', 'choose_bands_and_rows', 'fit_lsh',
    'similarity_to_distance', 'all_pairs_similarity_join', 'approx_knn',
    'signatures', 'signature_frame', 'buckets', 'candidate_pairs',
    'verify_pairs', 'validate_features', 'run_lsh',
]


def run_lsh(spark: SparkSession, features: DataFrame,
            config: PipelineConfig) -> dict[str, str]:
    """Run pair search and k-NN on Member 1's processed binary vectors.

    ``pairs`` retains the legacy ``candidate_pairs/`` location for Member 3,
    but contains threshold-qualified matches. ``candidates`` contains unique
    unfiltered candidates; ``verified`` also includes their exact scores.
    ``knn`` has query_id, id, rank, distance, similarity, with no threshold.
    Outputs must be new; existing benchmark artifacts are preserved.
    """
    from src.member2_workflow import (
        write_frame, write_json, RunGuard, bucket_statistics, enforce_occurrences,
    )

    b, r = band_settings(config)
    threshold = validate_threshold(config.similarity_threshold)
    output = Path(config.output_dir)
    paths = {key: str(output / folder) for key, folder in [
        ('pairs', 'candidate_pairs'), ('candidates', 'raw_candidates'),
        ('verified', 'verified_pairs'), ('knn', 'knn'),
    ]}
    for path in [*paths.values(), output / 'lsh_config.json', output / 'lsh_status.json']:
        if Path(path).exists():
            raise FileExistsError(f'Output exists: {path}; choose a new --output directory')

    # Member 1 canonicalizes IDs even when the raw CSV uses another column name.
    id_column = 'id' if 'id' in features.columns else config.id_column
    features = features.select(F.col(id_column).cast('string').alias('id'), 'features')
    cached = []
    def persist(frame):
        frame = frame.persist(StorageLevel.MEMORY_AND_DISK)
        cached.append(frame)
        return frame

    settings = {'bands': b, 'rows_per_band': r, 'signature_length': b*r,
                'threshold': threshold, 'seed': config.seed,
                'knn_method': 'Spark OR-based approxNearestNeighbors',
                'query_id': config.query_id, 'neighbors_k': config.neighbors_k,
                'output_paths': paths,
                'pairs_semantics': 'exact Jaccard >= threshold; legacy directory name'}
    status = {'status': 'running'}
    started = time.perf_counter()
    guard = RunGuard(spark, output, seconds=config.lsh_timeout_seconds)
    try:
        with guard:
            write_json(output / 'lsh_config.json', settings)
            validate_features(features)
            features = persist(features)
            status['documents'] = features.count()
            t = time.perf_counter()
            model = fit_lsh(features, config)
            hashed = persist(signature_frame(model, features))
            hashed.count()
            status['hash_seconds'] = time.perf_counter() - t
            t = time.perf_counter()
            bucket = persist(buckets(hashed, b, r))
            status.update(bucket_statistics(bucket))
            enforce_occurrences(status, config.max_bucket_pair_occurrences)
            guard.check()
            candidates = persist(candidate_pairs(bucket))
            status['candidates'] = candidates.count()
            verified = persist(verify_pairs(candidates, feature_indices(features)))
            verified.count()
            pairs = verified.filter(F.col('similarity') >= threshold)
            status['matches'] = pairs.count()
            status['search_seconds'] = time.perf_counter() - t
            guard.check()
            t = time.perf_counter()
            neighbors = persist(approx_knn(model, features, config))
            status['neighbors'] = neighbors.count()
            status['knn_seconds'] = time.perf_counter() - t
            t = time.perf_counter()
            for key, frame in [('candidates', candidates), ('verified', verified),
                               ('pairs', pairs), ('knn', neighbors)]:
                guard.check()
                write_frame(frame, paths[key])
            guard.check()
            status['export_seconds'] = time.perf_counter() - t
        status['status'] = 'complete'
        return paths
    except Exception as exc:
        status.update(status='incomplete', error=str(exc), limit_reason=guard.reason)
        raise
    finally:
        for frame in reversed(cached):
            frame.unpersist()
        status['total_seconds'] = time.perf_counter() - started
        write_json(output / 'lsh_status.json', status)
