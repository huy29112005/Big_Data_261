# Member 2: run on Kaggle

Upload `notebooks/02_lsh_experiments.ipynb` to Kaggle. It is self-contained: the
source engine and workflow are embedded, with no repository imports.

1. Attach Member 1's `arxiv_full_k3` Parquet dataset or notebook output.
2. Enable Internet for the dependency/Java setup cell. A GPU is unnecessary.
3. Set `INPUT_DIR` if automatic discovery finds zero or multiple datasets.
4. Run through the subset report and k-NN sections. `RUN_FULL` defaults to `False`.
5. Inspect `selection.json` and the recall evidence. To run the selected strategy
   once on the corpus, set `RUN_FULL=True` in the optional full-run cell and run
   that cell. Do not rerun configuration, which creates a new run directory.
6. Save a Kaggle notebook version and download `/kaggle/working/member2_lsh/<run_id>`.

The new experiment compares OR-only, pure AND, and three AND+OR layouts using
20 hashes and three seeds. Exact ground truth covers every pair among the saved
20,000 documents, processed in 128-row sparse blocks. This is bounded subset
auditing, not a full-corpus exact search. The SHA256 sample rank is portable;
the notebook explicitly records that it may select different IDs from the older
local benchmark's pandas hash ranking.

k-NN uses Spark's built-in OR-based search and is labeled separately from custom
banded pair search. It has no Jaccard cutoff and reports fewer-than-k results and
tie-aware recovery honestly. A synthetic-source relationship alone does not make
a pair relevant at Jaccard >= 0.8.

The full run is gated by measured subset eligibility, a 50-million bucket-pair
occurrence limit, a two-hour default timeout, and an 18 GiB saved-output budget.
On Kaggle the budget includes other files in `/kaggle/working`. Partial output is
retained with an incomplete status; no buckets are silently dropped. The notebook
never claims full-corpus recall without full-corpus ground truth.

## Repository maintenance

The canonical algorithms are in `src/lsh_core.py`; experiment orchestration is
in `src/member2_workflow.py`. Generate the notebook after changing either:

```powershell
python scripts/build_member2_notebook.py
python -m unittest tests.test_member2_notebook -v
.\.venv\Scripts\python.exe scripts/validate_member2_notebook.py
```

The standalone validation executes the embedded notebook definitions in a clean
process using a 40-document artificial corpus and a 20-document subset. It does
not touch the existing benchmark outputs or run real-data experiments. Its
acceptance evidence is saved in `reports/member2_notebook_validation.json`.

The CLI also consumes processed features directly:

```powershell
.\.venv\Scripts\python.exe main.py --stage lsh --features data/output/benchmark20k/subset.parquet --bands 5 --rows 4 --query-id 0704.0060 --output data/output/member2-demo
```

Choose a query ID actually present in your input; the example ID is not guaranteed
to be in a sampled subset. Existing explicit bands/rows are preserved. The legacy
`num_hash_tables` configuration property aliases custom `bands`; Spark receives
the derived `signature_length = bands * rows_per_band`.

Member 1's completed preprocessing update has been integrated from GitHub.
Member 3's general evaluation is still separate work; `main.py --stage all`
therefore still reaches Member 3's unfinished evaluation stage.

## Shared repository implementation

`src/lsh_engine.py` is the public API and pipeline runner; it exports the completed
functions from `src/lsh_core.py`. The notebook generator embeds that exact core,
not a second algorithm. The runner saves raw candidates, verified scores, final
matches, k-NN, configuration, timing and completion status. For compatibility,
`candidate_pairs/` contains final matches; unfiltered pairs are in `raw_candidates/`.
Use Python 3.10+ and Java 17/21, then install `requirements.txt` (Spark 4.0.4).
Use a new output directory for each run. Repository smoke validation:

```powershell
.\.venv\Scripts\python.exe scripts/validate_member2_repository.py
```

Both `drop_rate` (repository preprocessing) and `dup_drop_rate` (Member 1's
Kaggle output) are accepted by the notebook input loader.
