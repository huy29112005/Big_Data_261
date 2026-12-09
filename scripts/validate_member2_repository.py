"""Tiny repository/CLI integration check; never reads the downloaded corpus."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark_runtime import configure_runtime
from src.config import PipelineConfig
from src import lsh_core, lsh_engine
from src.member2_workflow import write_frame, read_frame, load_corpus, write_json
from src.preprocess import (build_spark_session, normalize_text, inject_near_duplicates,
                            tokenize, add_shingles, vectorize, read_feature_matrix)
from pyspark.ml.linalg import Vectors
from pyspark.sql import functions as F
import pyarrow.parquet as pq


def main():
    configure_runtime()
    for name in ['fit_lsh', 'collision_probability', 'choose_bands_and_rows',
                 'all_pairs_similarity_join', 'approx_knn', 'candidate_pairs', 'verify_pairs']:
        assert getattr(lsh_engine, name) is getattr(lsh_core, name), name
    with tempfile.TemporaryDirectory(prefix='member2-repository-') as temp:
        root = Path(temp)
        config = PipelineConfig(master='local[2]', driver_memory='2g', shuffle_partitions=2,
                                bands=20, rows_per_band=1, query_id='a', neighbors_k=2,
                                output_dir=root/'direct', inject_frac=0)
        spark = build_spark_session(config)
        spark.sparkContext.setLogLevel('ERROR')
        try:
            raw = spark.createDataFrame([('source', 'one two three four five', 'cs.AI')],
                                        'id string, text string, primary_category string')
            featured = vectorize(add_shingles(tokenize(inject_near_duplicates(
                normalize_text(raw, config), config), config), config), config)
            write_frame(featured.select('id', 'features', 'primary_category', 'source_id',
                                        'is_synthetic', 'drop_rate', 'n_shingles'), root/'member1')
            loaded = load_corpus(spark, root/'member1')
            assert loaded.count() == 1 and 'dup_drop_rate' in loaded.columns
            assert loaded.first().features.numNonzeros() == 3

            vectors = [('a', [1,2,3,4]), ('b', [1,2,3,4,5]),
                       ('c', [7,8]), ('d', [1,2,3,4])]
            fixture = spark.createDataFrame([(i, Vectors.sparse(10, xs, [1.]*len(xs)))
                                             for i, xs in vectors], ['id', 'features'])
            write_frame(fixture, root/'features')
            config.features_path = root/'features'
            config.id_column = 'raw_document_id'  # Member 1's output is already canonical.
            paths = lsh_engine.run_lsh(spark, read_feature_matrix(spark, config), config)
            matches = read_frame(spark, paths['pairs'])
            expected = {('a','b'), ('a','d'), ('b','d')}
            assert {(x.id_a, x.id_b) for x in matches.collect()} == expected
            assert matches.filter((F.col('id_a') == 'a') & (F.col('id_b') == 'b')).first().similarity == .8
            assert read_frame(spark, paths['candidates']).count() >= 3
            assert read_frame(spark, paths['verified']).count() >= 3
            assert read_frame(spark, paths['knn']).filter('id = query_id').count() == 0
            assert config.bands == 20 and config.rows_per_band == 1
            try:
                lsh_engine.run_lsh(spark, fixture, config)
                raise AssertionError('Existing output was overwritten')
            except FileExistsError:
                pass
            config.output_dir = root/'limited'
            config.max_bucket_pair_occurrences = 0
            try:
                lsh_engine.run_lsh(spark, fixture, config)
                raise AssertionError('Bucket limit was not enforced')
            except RuntimeError:
                pass
            limited = json.loads((config.output_dir/'lsh_status.json').read_text())
            assert limited['status'] == 'incomplete'
            assert 'bucket_occurrences_exceeded' in limited['error']
        finally:
            spark.stop()

        # A separate process proves main.py --stage lsh bypasses preprocessing.
        command = [sys.executable, 'main.py', '--stage', 'lsh', '--features', str(root/'features'),
                   '--output', str(root/'cli'), '--master', 'local[2]', '--bands', '20',
                   '--rows', '1', '--query-id', 'a', '--k', '2', '--seed', '42']
        subprocess.run(command, cwd=ROOT, check=True, timeout=300)
        cli = json.loads((root/'cli/lsh_status.json').read_text())
        assert cli['status'] == 'complete' and cli['matches'] == 3
        settings = json.loads((root/'cli/lsh_config.json').read_text())
        assert settings['signature_length'] == 20
        assert pq.read_table(root/'cli/knn').num_rows == 2
        evidence = {'status': 'passed', 'documents': 4, 'expected_matches': 3,
                    'shared_core_identity': True, 'member1_preprocessing_compatibility': True,
                    'repository_run_lsh': True, 'cli_processed_features': True,
                    'explicit_settings_preserved': True, 'bucket_limit_and_output_protection': True,
                    'real_corpus_executed': False}
        write_json(ROOT/'reports/member2_repository_validation.json', evidence)
        print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
