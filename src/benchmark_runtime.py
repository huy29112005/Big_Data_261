"""Process-local runtime configuration; never edits system settings."""
import os
import shutil
import sys
from pathlib import Path


def write_parquet(frame, destination):
    """Stream bounded output batches on Windows without Hadoop native binaries.

    Retrieval stays distributed in Spark. Export overhead is timed separately.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([(f.name, pa.string() if f.dataType.simpleString() == 'string' else pa.float64())
                        for f in frame.schema.fields])
    with pq.ParquetWriter(destination / 'part-00000.parquet', schema) as writer:
        batch = []
        for row in frame.toLocalIterator():
            batch.append(row.asDict())
            if len(batch) == 10000:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema)); batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))


def configure_runtime():
    os.environ['PYSPARK_PYTHON'] = sys.executable
    os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
    os.environ.setdefault('SPARK_LOCAL_IP', '127.0.0.1')
    java_home = os.environ.get('JAVA_HOME')
    executable = 'java.exe' if os.name == 'nt' else 'java'
    if not java_home or not (Path(java_home) / 'bin' / executable).exists():
        java = shutil.which('java')
        if java:
            os.environ['JAVA_HOME'] = str(Path(java).resolve().parent.parent)
