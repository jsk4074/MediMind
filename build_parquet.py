# build_parquet_arrow_stream.py
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from pathlib import Path

IN = Path("data/unziped/hosp")
OUT = Path("data/parquet/hosp"); OUT.mkdir(parents=True, exist_ok=True)

def stream_convert(name, pattern=None):
    # pattern lets you match .csv or .csv.gz
    pattern = pattern or f"{name}.csv*"
    files = sorted(IN.glob(pattern))
    if not files:
        print(f"[skip] {name}: no files")
        return
    out_file = OUT / f"{name}.parquet"
    print(f"[convert] {name} -> {out_file.name}")

    # CSV read options (tune block_size for memory)
    read_opts = pv.ReadOptions(block_size=1<<20)  # 1 MB chunks
    convert_opts = pv.ConvertOptions()            # infer types
    parse_opts = pv.ParseOptions(delimiter=",")

    writer = None
    for f in files:
        with pv.open_csv(f, read_options=read_opts,
                         convert_options=convert_opts,
                         parse_options=parse_opts) as reader:
            for batch in reader.to_batches():
                table = pa.Table.from_batches([batch])
                if writer is None:
                    writer = pq.ParquetWriter(out_file, table.schema, compression="zstd")
                writer.write_table(table)
    if writer:
        writer.close()
        print(f"  done: {out_file}")

for t in ["admissions","patients","icustays","diagnoses_icd","procedures_icd",
          "prescriptions","labevents","d_labitems"]:
    stream_convert(t)
print("Done")
