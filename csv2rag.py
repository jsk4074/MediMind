# fast_ingest_mimic_iv_to_faiss.py
import os
from pathlib import Path
from math import ceil

import duckdb
import pandas as pd
from tqdm import tqdm

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.faiss import DistanceStrategy


# ----------------------------
# Config
# ----------------------------
RAW_HOSP = Path("./data/unziped/hosp")
RAW_ICU  = Path("./data/unziped/icu")   # not used here but left for parity
PQ_HOSP  = Path("./data/parquet/hosp")
OUT_FAISS_DIR = Path("./vectorstores/mimic_iv_hadm_faiss")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 120
EMBED_BATCH_SIZE = 1024   # tune for RAM/CPU/GPU
PARQUET_COMPRESSION = "zstd"

# ----------------------------
# Utilities
# ----------------------------
def ensure_parquet_from_csv(csv_dir: Path, pq_dir: Path):
    """Convert all CSVs in csv_dir to Parquet in pq_dir (once), using DuckDB (parallel)."""
    pq_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        for csv in sorted(csv_dir.glob("*.csv")):
            pq = pq_dir / (csv.stem + ".parquet")
            if pq.exists():
                continue
            print(f"Converting → Parquet: {csv.name}")
            con.execute(f"""
                COPY (
                    SELECT * FROM read_csv_auto('{csv}', SAMPLE_SIZE=-1, PARALLEL=TRUE)
                )
                TO '{pq}' (FORMAT 'parquet', COMPRESSION '{PARQUET_COMPRESSION}');
            """)
    finally:
        con.close()

def preaggregate_labs(pq_hosp: Path) -> Path:
    """
    Create labs_agg.parquet with last/min/max per (hadm_id,itemid) via DuckDB.
    Uses arg_max(col, order_by) to get the value at the most recent charttime.
    """
    out_pq = pq_hosp / "labs_agg.parquet"
    if out_pq.exists():
        return out_pq

    print("Pre-aggregating labs (last/min/max) with DuckDB…")
    con = duckdb.connect()
    try:
        con.execute(f"""
            CREATE OR REPLACE TABLE labs_agg AS
            WITH src AS (
                SELECT
                    hadm_id,
                    itemid,
                    TRY_CAST(charttime AS TIMESTAMP) AS chart_ts,
                    valuenum,
                    valueuom,
                    flag
                FROM read_parquet('{(pq_hosp / 'labevents.parquet').as_posix()}')
            )
            SELECT
                hadm_id,
                itemid,
                arg_max(valueuom, chart_ts) AS valueuom,
                arg_max(flag,     chart_ts) AS flag,
                arg_max(valuenum, chart_ts) AS last_val,
                MAX(chart_ts)               AS last_time,
                MIN(valuenum)               AS min_val,
                MAX(valuenum)               AS max_val
            FROM src
            GROUP BY hadm_id, itemid;
        """)
        con.execute(f"""
            COPY labs_agg TO '{out_pq.as_posix()}'
            (FORMAT 'parquet', COMPRESSION '{PARQUET_COMPRESSION}');
        """)
    finally:
        con.close()

    return out_pq

def safe_read_parquet(path: Path, wanted_cols=None) -> pd.DataFrame:
    """
    Read a parquet file; if missing, return empty df.
    If wanted_cols is provided, keep only those that exist.
    """
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if wanted_cols is not None:
        keep = [c for c in wanted_cols if c in df.columns]
        if keep:
            df = df[keep]
        else:
            # if none of the wanted columns exist, return empty with those names for downstream merges
            df = pd.DataFrame(columns=wanted_cols)
    return df

def list_fillna(df: pd.DataFrame, cols):
    """Replace NaN in list-typed columns with empty lists (pandas requires per-cell assignment)."""
    for col in cols:
        if col not in df.columns:
            df[col] = [[]] * len(df)
            continue
        s = df[col].astype("object")
        mask = s.isna()
        if mask.any():
            s.loc[mask] = [[] for _ in range(mask.sum())]
        df[col] = s
    return df

# ----------------------------
# Main pipeline
# ----------------------------
def main():
    print("# Stage 0: CSV → Parquet (one-time, fast & parallel)")
    ensure_parquet_from_csv(RAW_HOSP, PQ_HOSP)

    print("# Stage 0.1: Pre-aggregate labs in DuckDB (last/min/max)")
    labs_agg_pq = preaggregate_labs(PQ_HOSP)

    print("# Stage 1: Load Parquet (selected columns, schema-aware)")
    admissions = safe_read_parquet(
        PQ_HOSP / "admissions.parquet",
        ["subject_id","hadm_id","admittime","dischtime","admission_type",
         "insurance","language","marital_status","deathtime","ethnicity"]  # 'ethnicity' may or may not exist here
    )
    patients = safe_read_parquet(
        PQ_HOSP / "patients.parquet",
        ["subject_id","ethnicity"]  # may be absent in some dumps
    )
    diagnoses = safe_read_parquet(
        PQ_HOSP / "diagnoses_icd.parquet",
        ["subject_id","hadm_id","seq_num","icd_code","icd_version"]
    )
    d_icd_diag = safe_read_parquet(
        PQ_HOSP / "d_icd_diagnoses.parquet",
        ["icd_code","icd_version","long_title"]
    )
    procedures = safe_read_parquet(
        PQ_HOSP / "procedures_icd.parquet",
        ["subject_id","hadm_id","seq_num","icd_code","icd_version"]
    )
    d_icd_proc = safe_read_parquet(
        PQ_HOSP / "d_icd_procedures.parquet",
        ["icd_code","icd_version","long_title"]
    )
    presc = safe_read_parquet(
        PQ_HOSP / "prescriptions.parquet",
        ["subject_id","hadm_id","starttime","stoptime","drug","formulary_drug_cd",
         "route","dose_val_rx","dose_unit_rx"]
    )
    d_labitems = safe_read_parquet(
        PQ_HOSP / "d_labitems.parquet",
        ["itemid","label","fluid","category"]
    )
    # optional DRG
    drg = safe_read_parquet(
        PQ_HOSP / "drgcodes.parquet",
        ["subject_id","hadm_id","drg_code","description"]
    )

    # labs agg (precomputed) + labels
    labs_agg = safe_read_parquet(labs_agg_pq, ["hadm_id","itemid","valueuom","flag","last_val","last_time","min_val","max_val"])
    if not labs_agg.empty and not d_labitems.empty:
        labs_agg = labs_agg.merge(d_labitems, on="itemid", how="left")

    print("# Stage 2: Enrich lookups")
    if not diagnoses.empty and not d_icd_diag.empty:
        diagnoses = diagnoses.merge(d_icd_diag, on=["icd_code","icd_version"], how="left")
    if not procedures.empty and not d_icd_proc.empty:
        procedures = procedures.merge(d_icd_proc, on=["icd_code","icd_version"], how="left")

    print("# Stage 3: Aggregate per-admission (fast)")
    # Diagnoses
    if not diagnoses.empty:
        diagnoses = diagnoses.sort_values(["hadm_id","seq_num"])
        dx_agg = (diagnoses
                  .groupby("hadm_id", sort=False)
                  .apply(lambda df: [f"{r.icd_code} (v{r.icd_version}): {r.long_title}"
                                     for _, r in df.iterrows()])
                  .rename("diagnoses_list")
                  .reset_index())
    else:
        dx_agg = pd.DataFrame(columns=["hadm_id","diagnoses_list"])

    # Procedures
    if not procedures.empty:
        procedures = procedures.sort_values(["hadm_id","seq_num"])
        px_agg = (procedures
                  .groupby("hadm_id", sort=False)
                  .apply(lambda df: [f"{r.icd_code} (v{r.icd_version}): {r.long_title}"
                                     for _, r in df.iterrows()])
                  .rename("procedures_list")
                  .reset_index())
    else:
        px_agg = pd.DataFrame(columns=["hadm_id","procedures_list"])

    # Medications
    def _summarize_meds(df):
        meds = []
        for _, r in df.sort_values("starttime").iterrows():
            meds.append(
                f"{r.drug} [{r.formulary_drug_cd}] {r.dose_val_rx or ''}{r.dose_unit_rx or ''} "
                f"route={r.route or ''} {r.starttime}→{r.stoptime}"
            )
        return meds[:50]
    if not presc.empty:
        meds_agg = (presc.groupby("hadm_id", sort=False)
                    .apply(_summarize_meds)
                    .rename("meds_list")
                    .reset_index())
    else:
        meds_agg = pd.DataFrame(columns=["hadm_id","meds_list"])

    # Labs summarize
    def _summarize_labs(df):
        out = []
        for _, r in df.sort_values("label").iterrows():
            u = r.valueuom or ""
            flag = f" ({r.flag})" if pd.notna(r.flag) else ""
            mm = ""
            if pd.notna(r.min_val) and pd.notna(r.max_val):
                mm = f" [min {r.min_val}, max {r.max_val}]"
            out.append(f"{r.label}: last {r.last_val}{u}{flag}{mm} at {r.last_time}")
        return out[:80]
    if not labs_agg.empty:
        labs_agg_hadm = (labs_agg.groupby("hadm_id", sort=False)
                         .apply(_summarize_labs)
                         .rename("labs_list")
                         .reset_index())
    else:
        labs_agg_hadm = pd.DataFrame(columns=["hadm_id","labs_list"])

    # DRG
    if not drg.empty:
        drg_agg = (drg.groupby("hadm_id", sort=False)
                   .apply(lambda df: [f"{r.drg_code}: {r.description}" for _, r in df.iterrows()])
                   .rename("drg_list")
                   .reset_index())
    else:
        drg_agg = pd.DataFrame(columns=["hadm_id","drg_list"])

    print("# Stage 4: Join frames")
    adm = admissions.copy()
    # ethnicity handling: prefer admissions.ethnicity; else merge from patients if available; else NA
    if "ethnicity" not in adm.columns or adm["ethnicity"].isna().all():
        if "ethnicity" in patients.columns:
            adm = adm.merge(patients[["subject_id","ethnicity"]].rename(columns={"ethnicity":"ethnicity_pt"}),
                            on="subject_id", how="left")
            if "ethnicity" in adm.columns:
                adm["ethnicity"] = adm["ethnicity"].fillna(adm["ethnicity_pt"])
            else:
                adm.rename(columns={"ethnicity_pt":"ethnicity"}, inplace=True)
        else:
            adm["ethnicity"] = "NA"

    # attach aggregates
    for frame in [dx_agg, px_agg, meds_agg, labs_agg_hadm, drg_agg]:
        if not frame.empty:
            adm = adm.merge(frame, on="hadm_id", how="left")

    adm = list_fillna(adm, ["diagnoses_list","procedures_list","meds_list","labs_list","drg_list"])

    print("# Stage 5: Build documents & chunk")
    def make_admission_text(r):
        header = (
            f"ADMISSION SUMMARY\n"
            f"Subject: {r.subject_id}  | HADM: {r.hadm_id}\n"
            f"Admit: {r.admittime}  | Discharge: {r.dischtime}\n"
            f"Type: {r.admission_type}  | Insurance: {r.insurance}\n"
            f"Ethnicity: {r.ethnicity if pd.notna(r.ethnicity) else 'NA'}  | DeathTime: {r.deathtime}\n"
            f"---\n"
        )
        dx = "Diagnoses:\n- " + "\n- ".join(r.diagnoses_list) if r.diagnoses_list else "Diagnoses: None\n"
        px = "\n\nProcedures:\n- " + "\n- ".join(r.procedures_list) if r.procedures_list else "\n\nProcedures: None"
        meds = "\n\nMedications (hospital stay):\n- " + "\n- ".join(r.meds_list) if r.meds_list else "\n\nMedications: None"
        labs = "\n\nLabs (salient):\n- " + "\n- ".join(r.labs_list) if r.labs_list else "\n\nLabs: None"
        drgtxt = "\n\nDRG:\n- " + "\n- ".join(r.drg_list) if r.drg_list else "\n\nDRG: None"
        return header + dx + px + meds + labs + drgtxt

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    docs = []
    for _, row in tqdm(adm.iterrows(), total=len(adm), desc="Render docs", unit="doc"):
        text = make_admission_text(row)
        meta = {
            "doctype": "admission_summary",
            "subject_id": int(row.subject_id),
            "hadm_id": int(row.hadm_id),
            "admittime": str(row.admittime),
            "dischtime": str(row.dischtime),
        }
        docs.append(Document(page_content=text, metadata=meta))

    chunked_docs = []
    for d in tqdm(docs, desc="Chunk docs", unit="doc"):
        for chunk in splitter.split_text(d.page_content):
            chunked_docs.append(Document(page_content=chunk, metadata=d.metadata))
    print(f"Total chunks: {len(chunked_docs):,}")

    print("# Stage 6: Embed + FAISS (batched, with progress)")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    num_batches = ceil(len(chunked_docs) / EMBED_BATCH_SIZE)
    vs = None
    for i in tqdm(range(num_batches), desc="Index batches", unit="batch"):
        batch_docs = chunked_docs[i*EMBED_BATCH_SIZE:(i+1)*EMBED_BATCH_SIZE]
        if vs is None:
            # initialize once; pick cosine (better for sentence-transformers)
            vs = FAISS.from_documents(
                batch_docs,
                embeddings,
                distance_strategy=DistanceStrategy.COSINE,
            )
        else:
            # append to the same index (no merge_from)
            vs.add_documents(batch_docs)

    OUT_FAISS_DIR.parent.mkdir(parents=True, exist_ok=True)
    vs.save_local(OUT_FAISS_DIR.as_posix())
    print(f"Saved FAISS index → {OUT_FAISS_DIR}")

if __name__ == "__main__":
    main()
