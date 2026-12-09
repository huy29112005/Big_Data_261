"""Generate the portable notebook from the tested source implementations."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
cells=[]


def md(text):
    cells.append({'cell_type':'markdown','metadata':{},'source':text.strip()+'\n'})


def code(text,tag):
    ast.parse(text)
    cells.append({'cell_type':'code','metadata':{'tags':[tag]},'source':text.strip()+'\n','execution_count':None,'outputs':[]})


def embedded(path):
    original=(ROOT/path).read_text(encoding='utf8')
    lines=original.splitlines()
    for node in ast.parse(original).body:
        if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('src.'):
            for i in range(node.lineno-1,node.end_lineno):lines[i]=''
    return '# Generated from '+path+'; source SHA256: '+hashlib.sha256(original.encode()).hexdigest()+'\n'+'\n'.join(lines)


md('''# Member 2 — Distributed LSH and retrieval on Kaggle

This notebook covers **M2-1 parameters**, **M2-2 MinHash**, **M2-3 similarity join**,
**M2-4 k-NN**, and **M2-5 experiments**. All implementation is embedded below;
you do not need the repository or local benchmark outputs.

1. Upload this notebook to Kaggle and attach Member 1's `arxiv_full_k3` dataset/notebook output.
2. Enable Internet for the setup cell. No GPU is needed: Spark uses up to four CPU cores on this one machine.
3. Review configuration, then run through the subset report. Setup installs missing dependencies.
4. Review the **new Kaggle results** before explicitly enabling the optional full run.
5. Save a notebook version and download outputs from `/kaggle/working/member2_lsh/<run_id>`.

No benchmark outputs are pre-filled. Existing local timings are not used.
Input is read-only. Output is capped at 18 GiB; Spark spill files are outside the download directory.

References: [Spark 4.0.4 requirements](https://spark.apache.org/docs/4.0.4/index.html),
[Kaggle notebooks and saved outputs](https://www.kaggle.com/docs/notebooks).''')
code('''from pathlib import Path
import time, uuid

INPUT_DIR = None  # e.g. '/kaggle/input/your-dataset/arxiv_full_k3'; auto-discover if None
OUTPUT_BASE = Path('/kaggle/working/member2_lsh')
RUN_ID = time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:6]
OUTPUT_DIR = OUTPUT_BASE / RUN_ID
SAMPLE_SIZE = 20_000
SAMPLE_SEED = 42
HASH_SEEDS = [42, 43, 44]
THRESHOLD = 0.8
SIGNATURE_LENGTH = 20
CONFIGURATIONS = [(20, 1), (10, 2), (5, 4), (4, 5), (1, 20)]
NEIGHBORS_K = 5
RUN_FULL = False  # Leave False for Run All; enable only in the final full-run cell.
FULL_SEED = 42
FULL_TIMEOUT_SECONDS = 2 * 60 * 60
SUBSET_TIMEOUT_SECONDS = 45 * 60
MAX_BUCKET_PAIR_OCCURRENCES = 50_000_000
OUTPUT_BUDGET_GIB = 18
INSTALL_JAVA_IF_NEEDED = True
print('This session will write to:', OUTPUT_DIR)
''','configuration')
md('''## Setup — run before importing PySpark

The setup checks the current kernel, installs missing packages and pins Spark 4.0.4.
If Java 17/21 is absent, it installs OpenJDK 17 using apt. Internet must be enabled;
an installation failure stops the notebook with the original error. Restart the
kernel if you previously imported another Spark version, then run from the top.''')
code('''import importlib.metadata, os, re, shutil, subprocess, sys

if sys.version_info < (3, 10):
    raise RuntimeError('Use a Kaggle Python 3.10+ kernel for this notebook.')
if 'pyspark' in sys.modules and sys.modules['pyspark'].__version__ != '4.0.4':
    raise RuntimeError('Restart the kernel before changing the imported Spark version.')
requirements = {'pyspark': 'pyspark==4.0.4', 'numpy': 'numpy>=1.26',
                'scipy': 'scipy>=1.11', 'pandas': 'pandas>=2.2,<3',
                'pyarrow': 'pyarrow>=14', 'psutil': 'psutil>=5.9', 'matplotlib': 'matplotlib>=3.7'}
needed = []
minimums = {'numpy': (1,26), 'scipy': (1,11), 'pandas': (2,2),
            'pyarrow': (14,0), 'psutil': (5,9), 'matplotlib': (3,7)}
for name, spec in requirements.items():
    try:
        version = importlib.metadata.version(name)
        if name == 'pyspark' and version != '4.0.4': needed.append(spec)
        if name in minimums:
            numbers = tuple(int(x) for x in re.findall(r'\\d+', version)[:2])
            if numbers < minimums[name] or (name == 'pandas' and numbers >= (3,0)):
                needed.append(spec)
    except importlib.metadata.PackageNotFoundError:
        needed.append(spec)
if needed:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', *needed])
java = shutil.which('java')
java_text = subprocess.run([java, '-version'], capture_output=True, text=True).stderr if java else ''
match = re.search(r'version "(\\d+)', java_text)
if not match or int(match.group(1)) not in (17, 21):
    if not INSTALL_JAVA_IF_NEEDED:
        raise RuntimeError('Install Java 17/21 or enable INSTALL_JAVA_IF_NEEDED.')
    subprocess.check_call(['apt-get', 'update', '-qq'])
    subprocess.check_call(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'])
    candidates = sorted(Path('/usr/lib/jvm').glob('*17*/bin/java'))
    if not candidates: raise RuntimeError('OpenJDK 17 installation was not found.')
    java = str(candidates[0])
os.environ['JAVA_HOME'] = str(Path(java).resolve().parent.parent)
os.environ['PATH'] = str(Path(java).resolve().parent) + os.pathsep + os.environ['PATH']
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
os.environ.setdefault('SPARK_LOCAL_IP', '127.0.0.1')
print(subprocess.run([java, '-version'], capture_output=True, text=True).stderr)
''','setup')
md('''## M2-1 to M2-4 — shared engine implementation

Each document is a set of occupied feature positions. Jaccard is intersection size
divided by union size. MinHash compresses those sets into signatures.

**AND inside a band, OR across bands:** a candidate shares one complete band.
For ideal independent hashes, `P(candidate | s) = 1 - (1 - s**r)**b`, with `K=b*r`.
OR-only is `(20,1)`; AND-only is `(1,20)`. A candidate is not yet a match:
we verify exact feature-set Jaccard and keep `similarity >= THRESHOLD`.

Spark receives `numHashTables=K` to create signatures. Our pair join groups these
into custom bands. Spark's built-in nearest-neighbor API instead ORs the individual
hash tables; it does **not** implement our banded pair-search rule.''')
code(embedded('src/lsh_core.py'),'shared-core')
code('''suggested_b, suggested_r = choose_bands_and_rows(THRESHOLD, target_probability=0.5, max_hashes=SIGNATURE_LENGTH)
print('Theoretical S-curve suggestion:', (suggested_b, suggested_r),
      'K=', suggested_b * suggested_r,
      'P(at threshold)=', collision_probability(THRESHOLD, suggested_b, suggested_r))
print('This suggestion does not replace the fixed-budget benchmark or certify 95% recall.')
''','parameter-example')
md('''## Experiment helpers

These helpers perform distributed sampling/search, blocked exact auditing, resource
checks, and output generation. Only the **bounded subset** is collected for the
SciPy reference. Full-corpus feature vectors and signatures remain in Spark.''')
code(embedded('src/member2_workflow.py'),'shared-workflow')
code(embedded('src/member2_checks.py'),'shared-checks')
md('''## Start Spark and run tiny correctness checks

This checks OR/AND behavior, Spark parity, exact boundary inclusion, sparse-vector
validation, k-NN edge cases, blocked ground truth, and resource-limit handling.
No large dataset is required for these fixtures.''')
code('''OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
spark = start_spark(OUTPUT_DIR)
checks = tiny_checks(spark, OUTPUT_DIR / 'tiny_checks')
write_json(OUTPUT_DIR / 'tiny_checks.json', {'passed': checks})
print('Passed:', *checks, sep='\\n- ')
''','tiny-tests')
md('''## Input validation and reproducible subset

The sample contains 18,000 proportionally stratified core documents plus endpoints
of 1,000 known synthetic-source pairs, with deduplication and filler to exactly
20,000. Strata use category and corpus shingle-count tertiles; known pairs also
use deletion-rate bins. SHA256 ID ranks and largest-remainder quotas are deterministic.

This is an **enriched** retrieval benchmark, not an unbiased estimate of natural
duplicate frequency. The sampling algorithm is recorded; it need not reproduce
the earlier local sample, which used a different ID-ranking implementation.''')
code('''source = discover_input(INPUT_DIR)
files = parquet_files(source)
write_json(OUTPUT_DIR / 'configuration.json', {
    'input': source, 'size': SAMPLE_SIZE, 'sample_seed': SAMPLE_SEED,
    'hash_seeds': HASH_SEEDS, 'threshold': THRESHOLD, 'signature_length': SIGNATURE_LENGTH,
    'configurations': CONFIGURATIONS, 'neighbors_k': NEIGHBORS_K,
    'run_full_default': False, 'full_seed': FULL_SEED, 'full_timeout_seconds': FULL_TIMEOUT_SECONDS,
    'max_bucket_pair_occurrences': MAX_BUCKET_PAIR_OCCURRENCES,
    'source_files': [{'name': p.name, 'bytes': p.stat().st_size} for p in files]})
with RunGuard(spark, OUTPUT_DIR, FULL_TIMEOUT_SECONDS, OUTPUT_BUDGET_GIB) as guard:
    corpus = load_corpus(spark, source)
    guard.check()
    subset, membership = prepare_subset(corpus, OUTPUT_DIR, SAMPLE_SIZE, SAMPLE_SEED)
    guard.check()
subset = subset.persist(StorageLevel.DISK_ONLY)
print('Subset documents:', subset.count())
display(pd.read_csv(OUTPUT_DIR / 'membership.csv', dtype={'id': str}).head())
display(json.loads((OUTPUT_DIR / 'sampling.json').read_text()))
''','prepare')
md('''## Exact ground truth for the entire subset

For 20,000 documents there are **199,990,000 unique pairs**. We check all of them
in 128-row sparse blocks, saving only threshold-qualified pairs and aggregate
similarity bins. No full dense matrix or 200-million-row result is held in memory.

This provides entire-subset recall, unlike the earlier 3,981-document audit.
The reference concerns hashed feature-set overlap, not human judgments of meaning.
Its SciPy timing is an audit cost, not evidence of Spark speedup.''')
code('''if SIGNATURE_LENGTH != 20 or any(b*r != SIGNATURE_LENGTH for b,r in CONFIGURATIONS):
    raise ValueError('This experiment requires K=20 for every strategy.')
with RunGuard(spark, OUTPUT_DIR, FULL_TIMEOUT_SECONDS, OUTPUT_BUDGET_GIB) as guard:
    exact_summary = exact_reference(subset, OUTPUT_DIR / 'exact', THRESHOLD, CONFIGURATIONS, guard)
display(exact_summary)
''','oracle')
md('''## Five strategies × three seeds

Each seed shares the same 20-value signature across all five layouts. Run order
rotates to reduce order effects. The notebook records completed Spark actions,
candidate volume, exact precision/recall, known-pair recovery, and export time.

The 50-million bucket-occurrence gate applies before the candidate join. Timeouts
and failures remain visible; they are never treated as successful zero-time runs.''')
code('''results, selected_configuration = benchmark_subset(
    subset, membership, OUTPUT_DIR, CONFIGURATIONS, HASH_SEEDS, THRESHOLD,
    MAX_BUCKET_PAIR_OCCURRENCES, SUBSET_TIMEOUT_SECONDS)
strategy_summary = render_report(OUTPUT_DIR, results, CONFIGURATIONS, HASH_SEEDS, THRESHOLD)
display(strategy_summary)
from IPython.display import Image, Markdown, display
display(Image(filename=str(OUTPUT_DIR / 'comparison.png')))
display(pd.read_csv(OUTPUT_DIR / 'collision_bin_populations.csv'))
display(json.loads((OUTPUT_DIR / 'ground_truth_evidence.json').read_text()))
display(json.loads((OUTPUT_DIR / 'selection.json').read_text()))
''','benchmark')
md('''## M2-4 — nearest neighbors

Ten fixed queries (five core and five selected synthetic documents, with deterministic
deduplication/fill) use Spark's **OR-based** `approxNearestNeighbors` with `k=5`.
There is no pair threshold. Exact query-to-subset distances provide tie-aware top-five
recovery: boundary ties receive credit, but cannot compensate for missing closer items.

This metric is not precision over threshold-qualified pairs and is not the scaffold's
ambiguous threshold-based “Recall@k.” Fewer than five candidates are reported honestly.''')
code('''with RunGuard(spark, OUTPUT_DIR, SUBSET_TIMEOUT_SECONDS, OUTPUT_BUDGET_GIB):
    knn_metrics = knn_demo(subset, membership, OUTPUT_DIR, NEIGHBORS_K, HASH_SEEDS[0])
display(knn_metrics)
display(pd.read_csv(OUTPUT_DIR / 'knn_neighbors.csv', dtype={'id': str, 'query_id': str}).head(15))
''','knn')
md('''## Optional single full-corpus run — disabled by default

Review the subset report first. If no strategy meets every gate, the full run is
blocked. To run, set `RUN_FULL = True` **in the cell below**, without rerunning the
configuration cell (which creates a new output path).

This performs one selected configuration at seed 42, with disk-backed signatures,
128 shuffle partitions, the same bucket-occurrence limit and a two-hour default
timeout. It writes matches and one query's neighbors. There is **no exhaustive
full-corpus ground truth**, so it must not claim full-corpus recall.

An existing `full_run` directory prevents accidental reruns. A resource stop is
reported as incomplete with retained diagnostics; no buckets are silently dropped.''')
code('''# RUN_FULL = True  # Uncomment only after reviewing the subset results.
if RUN_FULL:
    recorded_selection = json.loads((OUTPUT_DIR / 'selection.json').read_text())
    if recorded_selection['threshold'] != THRESHOLD or recorded_selection['configuration'] != selected_configuration:
        raise ValueError('Selection/configuration changed. Rerun the subset experiment in a new output directory.')
    subset.unpersist()
full_status = run_full_corpus(
    corpus, OUTPUT_DIR, selected_configuration, enabled=RUN_FULL, seed=FULL_SEED,
    threshold=THRESHOLD, k=NEIGHBORS_K, timeout=FULL_TIMEOUT_SECONDS,
    max_occurrences=MAX_BUCKET_PAIR_OCCURRENCES)
if full_status is not None:
    display(full_status)
''','full-run')
md('''## Download and handoff to Member 3

Save a notebook version to retain outputs. The output directory contains:

- `subset/`, `membership.csv`, `known_pairs/`, `sampling.json`: reproducible data and labels.
- `exact/ground_truth.parquet`: `id_a`, `id_b`, `similarity`, `distance`, for **all qualifying subset pairs**.
- `results.json`, `metrics.csv`, `strategy_summary.csv`, `selection.json`: metrics, denominators, status, chosen parameters.
- `runs/*/candidates/`: unique `id_a`, `id_b` before threshold filtering.
- `runs/*/matches/`: verified pairs with exact similarity/distance.
- `comparison.png`, `collision_bin_populations.csv`, `report.md`: comparisons and interpretation.
- `knn_metrics.csv`, `knn_neighbors.csv`: separate OR-based ANN results.
- `environment.json`, `configuration.json`: runtime and source metadata.
- Optional `full_run/status.json`, `full_run/matches/`, `full_run/knn/`.

**Interpretation:** exact Jaccard is based on hashed features. A synthetic-source
relationship does not imply similarity >=0.8. Ground-truth overlap identifies
whether the audit adds original-to-original evidence. Observed 95% recall is a
selection criterion, not a guarantee; Wilson intervals are descriptive for related
pairs. Hash/search time excludes evaluation/export; total run time includes them.
Do not compare local and Kaggle timings as if hardware were identical.

Member 3 can reuse the pair schemas and measured times directly from Member 1's processed
feature data. Full project evaluation beyond these outputs
remains Member 3's responsibility.''')
code('''from IPython.display import FileLink
display(Markdown((OUTPUT_DIR / 'report.md').read_text()))
for filename in ['report.md', 'metrics.csv', 'strategy_summary.csv', 'comparison.png',
                 'knn_metrics.csv', 'selection.json']:
    display(FileLink(str(OUTPUT_DIR / filename)))
print('Download the output directory from Kaggle:', OUTPUT_DIR)
# Stop Spark only when finished. If you still want to run the optional full cell, keep it alive.
# spark.stop()
''','handoff')

for i,cell in enumerate(cells):cell['id']=f'member2-{i:02d}'
notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
          'language_info':{'name':'python','version':'3.10'},'member2_generated_from':['src/lsh_core.py','src/member2_workflow.py','src/member2_checks.py']},
          'nbformat':4,'nbformat_minor':5}
path=ROOT/'notebooks/02_lsh_experiments.ipynb'
path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf8')
print(path)
