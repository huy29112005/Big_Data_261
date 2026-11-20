"""Shared pipeline settings.

This module is shared scaffolding. Algorithm work stays in the member modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PipelineConfig:
    """Knobs for ingestion, LSH, and evaluation.

    Custom banding uses K = bands * rows_per_band Spark MinHash values.
    Pair verification includes exact Jaccard similarity >= similarity_threshold.
    Spark k-NN uses distance = 1 - similarity and has no threshold cutoff.
    """

    app_name: str = "distributed-lsh"
    master: str = "local[*]"
    input_path: Path = PROJECT_ROOT / "data" / "samples" / "questions_sample.csv"
    pairs_path: Path = PROJECT_ROOT / "data" / "samples" / "duplicate_pairs.csv"
    id_column: str = "id"
    text_column: str = "text"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    features_path: Path | None = None
    output_dir: Path = PROJECT_ROOT / "data" / "output"
    figures_dir: Path = PROJECT_ROOT / "reports" / "figures"

    driver_memory: str = "4g"
    min_chars: int = 0
    drop_exact_duplicates: bool = True
    inject_frac: float = 0.01
    max_dup_drop_rate: float = 0.30

    shingle_size: int = 3
    num_features: int = 1 << 18
    vectorizer: str = "hashing_tf"  # hashing_tf | count_vectorizer

    lsh_family: str = "minhash"  # MinHash/Jaccard only
    bands: int = 5
    rows_per_band: int = 4
    band_grid: tuple[int, ...] = (5, 10, 20)
    row_grid: tuple[int, ...] = (2, 3, 4)
    similarity_threshold: float = 0.8
    neighbors_k: int = 5
    query_id: str = "1"

    ground_truth_sample_size: int = 200
    seed: int = 42
    shuffle_partitions: int = 8
    lsh_timeout_seconds: int = 45 * 60
    max_bucket_pair_occurrences: int = 50_000_000

    @property
    def signature_length(self) -> int:
        return self.bands * self.rows_per_band

    @property
    def num_hash_tables(self) -> int:
        """Legacy alias for bands. Spark receives signature_length instead."""
        return self.bands

    @num_hash_tables.setter
    def num_hash_tables(self, value: int) -> None:
        self.bands = value
