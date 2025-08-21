# rag_server.py  (v3.0 — RAG + meta stats + full data dump)

import os
import math
import re
import traceback
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm 
import time

import requests
from requests.adapters import HTTPAdapter, Retry

from fastapi import FastAPI, Request, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Embeddings + FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

from pathlib import Path
import pandas as pd
from risk_predictor import RiskPredictor

# =======================
# Config via ENV
# =======================
# One or many FAISS index directories (comma-separated). Each dir contains the FAISS files (.faiss + .pkl)
INDEX_DIRS = [
    p.strip()
    for p in os.getenv("INDEX_DIRS", os.getenv("INDEX_DIR", "vectorstores/mimic_iv_hadm_faiss")).split(",")
    if p.strip()
]

# Embedding model (query-time only)
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "cuda")  # "cuda" to use GPU for query embeddings

# Retrieval knobs (normal RAG mode)
RETRIEVE_K = int(os.getenv("RETRIEVE_K", "40"))
SCORE_RERANK = os.getenv("SCORE_RERANK", "true").lower() == "true"
DEDUP_BY_TEXT = os.getenv("DEDUP_BY_TEXT", "true").lower() == "true"

# Context packing (approximate; ~4 chars/token default)
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "6000"))
CHARS_PER_TOKEN = float(os.getenv("CHARS_PER_TOKEN", "4.0"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", str(int(MAX_CONTEXT_TOKENS * CHARS_PER_TOKEN))))

# Full-dump controls
FULL_RETRIEVE_K = int(os.getenv("FULL_RETRIEVE_K", "1000"))   # big retrieval for full dumps
FULL_MAX_CHARS  = int(os.getenv("FULL_MAX_CHARS", "200000"))  # max characters returned by full dump in chat
PAGE_MAX_CHARS  = int(os.getenv("PAGE_MAX_CHARS", "30000"))   # page size for /v1/rag/full

# Optional uniques for stats (slower at startup if true)
COMPUTE_UNIQUES = os.getenv("COMPUTE_UNIQUES", "false").lower() == "true"

# Prompt style (kept simple per your last code)
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a clinical assistant. Use the retrieved MIMIC-IV context below."
    "Cite snippets like [1], [2] in your answer."
)

# Ollama
OLLAMA_HOST  = os.getenv("OLLAMA_HOST", "http://localhost:21434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
KEEP_ALIVE_SEC = int(os.getenv("OLLAMA_KEEP_ALIVE", "1800"))
CONNECT_TIMEOUT = int(os.getenv("CONNECT_TIMEOUT", "240"))
READ_TIMEOUT    = int(os.getenv("READ_TIMEOUT", "600"))

# HTTP session w/ retries
def make_session():
    s = requests.Session()
    retries = Retry(
        total=3, backoff_factor=1.5,
        status_forcelist=[429, 502, 503, 504],
        allowed_methods=["GET", "POST"]
    )
    s.mount("http://", HTTPAdapter(max_retries=retries))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    return s

SESSION = make_session()

# =======================
# FastAPI app
# =======================
app = FastAPI(title="MIMIC-IV FAISS RAG → Ollama (OpenAI-compatible)", version="3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)

@app.exception_handler(Exception)
async def json_exception_handler(request: Request, exc: Exception):
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return JSONResponse(status_code=500, content={"error": "internal_server_error", "detail": str(exc), "trace": tb[:3000]})

# =======================
# OpenAI-compatible models
# =======================
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: float = 0.2
    max_tokens: int = 100000
    top_p: float = 0.95
    stream: bool = False

# =======================
# Load embeddings + FAISS
# =======================
def load_vectorstores() -> List[Tuple[str, FAISS]]:
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": EMBED_DEVICE})
    stores: List[Tuple[str, FAISS]] = []
    for d in INDEX_DIRS:
        if not os.path.isdir(d):
            raise RuntimeError(f"Index directory not found: {d}")
        vs = FAISS.load_local(d, emb, allow_dangerous_deserialization=True)
        stores.append((d, vs))
    return stores

STORES = load_vectorstores()

# --- GPU-accelerate FAISS if available (multi-GPU shard, timed & sized) ---
try:
    import faiss
    gpu_count = faiss.get_num_gpus()
    print(f"[FAISS] Detected {gpu_count} GPU(s)")
    if gpu_count > 0:
        for path, store in STORES:
            idx = store.index
            d = getattr(idx, "d", None)
            ntotal = int(getattr(idx, "ntotal", 0))
            if d is not None:
                bytes_est = ntotal * d * 4
                print(f"[FAISS] {path}: ntotal={ntotal:,}, dim={d}, ~{bytes_est/1e9:.2f} GB to move")
            else:
                print(f"[FAISS] {path}: (dim unknown), ntotal={ntotal:,}")

        co = faiss.GpuClonerOptions()
        co.useFloat16 = True

        t0 = time.time()
        for path, store in STORES:
            cpu_index = store.index
            if gpu_count == 1:
                res = faiss.StandardGpuResources()
                gpu_index = faiss.index_cpu_to_gpu(res, 0, cpu_index, co)
            else:
                # Manual shards for older FAISS
                res_list = [faiss.StandardGpuResources() for _ in range(gpu_count)]
                gpu_index = faiss.IndexShards(False, False)  # no keyword args in old API
                gpu_index.d = cpu_index.d  # set dim manually
                for dev in range(gpu_count):
                    sub = faiss.index_cpu_to_gpu(res_list[dev], dev, cpu_index, co)
                    gpu_index.add_shard(sub)
            store.index = gpu_index
        t1 = time.time()
        print(f"[FAISS] Index(es) on GPU in {t1 - t0:.1f} sec")
    else:
        print("[FAISS] No GPU detected; using CPU index.")
except Exception as e:
    print(f"[FAISS] GPU acceleration not enabled: {e}")

# =======================
# Error handle
# =======================

def call_ollama(messages, temperature=0.0, top_p=0.9, max_tokens=512):
    try:
        payload = {"model": OLLAMA_MODEL, "messages": messages,
                   "options": {"temperature": temperature, "top_p": top_p},
                   "stream": False}
        r = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        return data.get("message", {}).get("content", "")
    except requests.exceptions.Timeout:
        return "ERROR: Ollama request timed out"
    except requests.exceptions.HTTPError as e:
        return f"ERROR: Ollama HTTP error {e.response.status_code}: {e.response.text[:200]}"
    except ValueError:
        # JSON decode failed → likely HTML response
        return f"ERROR: Non-JSON response from Ollama: {r.text[:200]}"
    except Exception as e:
        return f"ERROR: Ollama call failed: {e}"

# =======================
# Stats cache (lazy)
# =======================
_STATS_CACHE: Optional[Dict[str, Any]] = None

def compute_stats(force: bool = False) -> Dict[str, Any]:
    global _STATS_CACHE
    if _STATS_CACHE is not None and not force:
        return _STATS_CACHE

    totals = {"stores": [], "total_vectors": 0, "total_docs": 0}
    total_unique_hadm = set()
    total_unique_subj = set()

    for path, store in STORES:
        vecs = int(getattr(store.index, "ntotal", 0))
        ds = getattr(store, "docstore", None)
        mapping = getattr(ds, "_dict", {}) if ds is not None else {}
        doc_count = len(mapping)

        hadm_ids = set()
        subj_ids = set()
        if COMPUTE_UNIQUES and mapping:
            for doc in mapping.values():
                if isinstance(doc, Document):
                    md = doc.metadata or {}
                    if "hadm_id" in md: hadm_ids.add(md["hadm_id"])
                    if "subject_id" in md: subj_ids.add(md["subject_id"])

        totals["stores"].append({
            "path": path,
            "vectors": vecs,
            "documents": doc_count,
            "unique_hadm": len(hadm_ids) if COMPUTE_UNIQUES else None,
            "unique_subjects": len(subj_ids) if COMPUTE_UNIQUES else None,
        })
        totals["total_vectors"] += vecs
        totals["total_docs"] += doc_count
        if COMPUTE_UNIQUES:
            total_unique_hadm |= hadm_ids
            total_unique_subj |= subj_ids

    if COMPUTE_UNIQUES:
        totals["total_unique_hadm"] = len(total_unique_hadm)
        totals["total_unique_subjects"] = len(total_unique_subj)

    _STATS_CACHE = totals
    return totals

# =======================
# Retrieval helpers
# =======================
def retrieve_across_stores(query: str, k: int) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for name, store in STORES:
        docs = store.similarity_search_with_score(query, k=k)
        for d, score in docs:
            merged.append({"text": d.page_content, "score": float(score), "meta": d.metadata, "store": name})
    if SCORE_RERANK:
        merged.sort(key=lambda x: x["score"])  # lower distance = better
    return merged[:k]

def dedup_text(snips: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for s in snips:
        key = s["text"].strip()[:2000]  # cheap key
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out

def render_block(idx: int, text: str, meta: Dict[str, Any]) -> str:
    return f"[{idx}] (subj={meta.get('subject_id')}, hadm={meta.get('hadm_id')})\n{text}\n\n"

def pack_snippets(snips: List[Dict[str, Any]], max_chars: int) -> List[Dict[str, Any]]:
    total = 0
    packed = []
    for i, s in enumerate(snips, start=1):
        block = render_block(i, s["text"], s.get("meta", {}))
        if total + len(block) <= max_chars:
            s["rendered"] = block
            s["idx"] = len(packed) + 1
            packed.append(s)
            total += len(block)
        else:
            break
    # Renumber (in case of dedup/trunc)
    for j, s in enumerate(packed, start=1):
        s["rendered"] = s["rendered"].replace(f"[{s.get('idx', j)}]", f"[{j}]", 1)
        s["idx"] = j
    return packed

def build_messages(user_query: str, packed_snips: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    ctx_block = "".join(s["rendered"] for s in packed_snips)
    user = f"Retrieved context:\n{ctx_block}\nUser question:\n{user_query}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

# Direct metadata scans (no embedding)
def docs_by_metadata(hadm_id: Optional[int] = None, subject_id: Optional[int] = None, limit: Optional[int] = None) -> List[Document]:
    out: List[Document] = []
    for _, store in STORES:
        ds = getattr(store, "docstore", None)
        mapping = getattr(ds, "_dict", {}) if ds is not None else {}
        for doc in mapping.values():
            if not isinstance(doc, Document):
                continue
            md = doc.metadata or {}
            if hadm_id is not None and md.get("hadm_id") != hadm_id:
                continue
            if subject_id is not None and md.get("subject_id") != subject_id:
                continue
            out.append(doc)
            if limit and len(out) >= limit:
                return out
    return out

def build_full_text_from_docs(docs: List[Document], max_chars: int) -> Tuple[str, int]:
    total = 0
    parts = []
    used = 0
    for i, d in enumerate(docs, start=1):
        block = render_block(i, d.page_content, d.metadata or {})
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
        used += 1
    return "".join(parts), used

def build_full_text_from_snips(snips: List[Dict[str, Any]], max_chars: int) -> Tuple[str, int]:
    total = 0
    parts = []
    used = 0
    for i, s in enumerate(snips, start=1):
        block = render_block(i, s["text"], s.get("meta", {}))
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
        used += 1
    return "".join(parts), used

# =======================
# Meta & full-dump intents
# =======================
_META_PAT = re.compile(r"\b(how\s+many|how much|count|size|how big|what'?s\s+the\s+(?:count|size))\b", re.I)
def is_meta_count_query(text: str) -> bool:
    if not text: return False
    if _META_PAT.search(text): return True
    t = text.lower()
    return any(p in t for p in ["how many data", "how many docs", "how many records", "how many chunks"])

_FULL_PAT = re.compile(r"\b(full\s+(?:data|dump|context)|show\s+all|dump\s+all|entire\s+(?:record|context))\b", re.I)
def is_full_dump_query(text: str) -> bool:
    return bool(text and _FULL_PAT.search(text))

_HADM_PAT = re.compile(r"\bhadm(?:_id)?\s*[:=]?\s*(\d+)\b", re.I)
_SUBJ_PAT = re.compile(r"\bsubject(?:_id)?\s*[:=]?\s*(\d+)\b", re.I)
def extract_ids(text: str):
    hadm = None
    subj = None
    if text:
        m = _HADM_PAT.search(text);  hadm = int(m.group(1)) if m else None
        m = _SUBJ_PAT.search(text);  subj = int(m.group(1)) if m else None
    return hadm, subj

# ---- Robust JSON extractor for LLM output ----
def _force_json(text: str) -> dict:
    """Extract final JSON object from an LLM string (tolerant of fences/prose)."""
    import json, re
    if not text:
        return {}
    # grab the last {...} block
    m = re.search(r"\{[\s\S]*\}\s*$", text)
    blob = m.group(0) if m else text
    blob = blob.strip().strip("`").strip()
    try:
        return json.loads(blob)
    except Exception:
        s, e = blob.find("{"), blob.rfind("}")
        if s >= 0 and e > s:
            try:
                return json.loads(blob[s:e+1])
            except Exception:
                return {}
        return {}

# =======================
# Ollama callers (fallback chain)
# =======================
def _call_openai_v1(messages, temperature, top_p, max_tokens) -> Optional[str]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    r = SESSION.post(f"{OLLAMA_HOST}/v1/chat/completions", json=payload, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    if r.status_code == 200:
        data = r.json()
        return data["choices"][0]["message"]["content"]
    return None

def _call_api_chat(messages, temperature, top_p) -> Optional[str]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "options": {"temperature": temperature, "top_p": top_p, "keep_alive": KEEP_ALIVE_SEC},
        "stream": False,
    }
    r = SESSION.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    if r.status_code == 200:
        data = r.json()
        return (data.get("message") or {}).get("content") or data.get("response")
    return None

def _call_api_generate(messages, temperature, top_p) -> str:
    sys_txt = "\n".join(m["content"] for m in messages if m["role"] == "system")
    usr_txt = "\n".join(m["content"] for m in messages if m["role"] == "user")
    prompt = (sys_txt + "\n\n" if sys_txt else "") + usr_txt
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "options": {"temperature": temperature, "top_p": top_p, "keep_alive": KEEP_ALIVE_SEC},
        "stream": False,
    }
    r = SESSION.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    if r.status_code != 200:
        raise RuntimeError(f"Ollama /api/generate failed {r.status_code}: {r.text[:500]}")
    return r.json().get("response", "")

def call_ollama(messages, temperature=0.2, top_p=0.95, max_tokens=800) -> str:
    try:
        out = _call_openai_v1(messages, temperature, top_p, max_tokens)
        if out is not None:
            return out
    except Exception:
        pass
    try:
        out = _call_api_chat(messages, temperature, top_p)
        if out is not None:
            return out
    except Exception:
        pass
    return _call_api_generate(messages, temperature, top_p)

def warm_model():
    try:
        payload = {"model": OLLAMA_MODEL, "prompt": "", "stream": False,
                   "options": {"num_ctx": 2048, "keep_alive": KEEP_ALIVE_SEC}}
        SESSION.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=(5, 60))
    except Exception:
        pass

warm_model()

# =======================
# Routes
# =======================
@app.get("/health")
def health():
    checks = {}
    try:
        r = SESSION.get(f"{OLLAMA_HOST}/api/tags", timeout=(3, 5))
        checks["ollama_api_tags"] = r.status_code
    except Exception as e:
        checks["ollama_api_tags"] = f"ERR: {e}"
    try:
        r = SESSION.get(f"{OLLAMA_HOST}/v1/models", timeout=(3, 5))
        checks["ollama_v1_models"] = r.status_code
    except Exception as e:
        checks["ollama_v1_models"] = f"ERR: {e}"
    stats = compute_stats(force=False)
    return {
        "ok": True,
        "index_dirs": INDEX_DIRS,
        "embed_model": EMBED_MODEL,
        "embed_device": EMBED_DEVICE,
        "ollama_host": OLLAMA_HOST,
        "ollama_model": OLLAMA_MODEL,
        "retrieve_k": RETRIEVE_K,
        "budget_chars": MAX_CONTEXT_CHARS,
        "stats_summary": {k: stats[k] for k in ("total_vectors", "total_docs")},
        "checks": checks,
    }

@app.get("/v1/rag/stats")
def rag_stats():
    """Return counts: vectors, docstore size, and optionally uniques."""
    return compute_stats(force=False)

@app.get("/v1/rag/full")
def rag_full(
    q: str = Query("", description="free-text query; if empty, uses filters only"),
    hadm_id: Optional[int] = Query(None),
    subject_id: Optional[int] = Query(None),
    k: int = Query(FULL_RETRIEVE_K, ge=1, le=100000),
    page: int = Query(1, ge=1),
    page_chars: int = Query(PAGE_MAX_CHARS, ge=1000, le=2_000_000),
):
    """
    Return raw context (no LLM).
    - With hadm_id/subject_id: dump ALL matching docs (paginated by characters).
    - Else: retrieve k results by similarity, dedup, then dump (paginated).
    """
    if hadm_id is not None or subject_id is not None:
        docs = docs_by_metadata(hadm_id=hadm_id, subject_id=subject_id)
        docs.sort(key=lambda d: (d.metadata.get("hadm_id"), d.metadata.get("subject_id"), d.metadata.get("admittime", "")))
        raw, used = build_full_text_from_docs(docs, max_chars=page_chars * page)
    else:
        snips = retrieve_across_stores(q, k=k)
        if DEDUP_BY_TEXT:
            snips = dedup_text(snips)
        raw, used = build_full_text_from_snips(snips, max_chars=page_chars * page)

    start = (page - 1) * page_chars
    end = start + page_chars
    total_chars = len(raw)
    total_pages = (total_chars + page_chars - 1) // page_chars if total_chars else 1

    return {
        "query": q,
        "hadm_id": hadm_id,
        "subject_id": subject_id,
        "k": k,
        "page": page,
        "page_chars": page_chars,
        "total_chars": total_chars,
        "total_pages": total_pages,
        "used_blocks": used,
        "content": raw[start:end],
    }

@app.get("/v1/models")
def list_models():
    # same id you’ll select in OpenWebUI
    return {"object": "list", "data": [{"id": "medimind_v0.4_dev", "object": "model"}]}

@app.post("/v1/predict_llm")
def predict_llm(
    hadm_id: Optional[int] = Query(None, description="Admission ID to ground context"),
    q: str = Query("", description="Free-text if no HADM (e.g., 'hadm 21471560 sepsis')"),
    tasks: str = Query("death,icu", description="Comma-separated tasks, e.g. 'death,icu,readmit_30d'"),
    k_ctx: int = Query(100, ge=20, le=500, description="How many chunks to retrieve"),
    max_chars: int = Query(12000, ge=2000, le=30000, description="Context character budget"),
):
    """
    LLM-only risk estimation based on retrieved RAG context.
    Returns STRICT JSON with prob in [0,1], band, decision, evidence (citations), and abstain flag.
    """
    query = q.strip() or (f"hadm {hadm_id}" if hadm_id is not None else "")
    if not query:
        return JSONResponse(status_code=400, content={"error": "bad_request", "detail": "Provide hadm_id or q"})

    # Retrieve & pack context
    snips = retrieve_across_stores(query, k=k_ctx)
    if DEDUP_BY_TEXT:
        snips = dedup_text(snips)
    packed = pack_snippets(snips, max_chars=max_chars)
    if not packed:
        return {"ok": True, "query": query, "result": {"abstain": True, "reason": "No context retrieved"}}

    ctx_block = "".join(s["rendered"] for s in packed)
    task_list = [t.strip().lower() for t in tasks.split(",") if t.strip()]

    # Simple, tunable probability bands per task
    rubric = {
        "death":       {"low": [0.00, 0.15], "moderate": [0.15, 0.35], "high": [0.35, 1.00]},
        "icu":         {"low": [0.00, 0.20], "moderate": [0.20, 0.50], "high": [0.50, 1.00]},
        "readmit_30d": {"low": [0.00, 0.15], "moderate": [0.15, 0.35], "high": [0.35, 1.00]},
    }

    system = (
        # "You are a careful clinical assistant. Using ONLY the retrieved MIMIC-IV context, "
        "You are a clinical assistant. Using the retrieved MIMIC-IV context, "
        "estimate requested risks and return JSON."
        # "If information is insufficient or conflicting, set abstain=true and explain briefly."
    )

    schema_hint = {
        "type": "object",
        "properties": {
            "abstain": {"type": "boolean"},
            "reason": {"type": "string"},
            "tasks": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "prob": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "band": {"type": "string", "enum": ["low", "moderate", "high"]},
                        "decision": {"type": "string", "enum": ["LOW", "HIGH"]},
                        "evidence": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["prob", "band", "decision", "evidence"]
                }
            }
        },
        "required": ["abstain", "tasks"]
    }

    lines = [
        # "Return ONLY JSON, no prose, matching this schema:",
        f"{schema_hint}",
        "",
        "Rules:",
        "1) Cite snippets like [1], [2] in 'evidence'.",
        "2) prob must be between 0.0 and 1.0.",
        "3) Choose band (low/moderate/high) using task rubrics.",
        "4) decision is 'HIGH' iff prob >= high.low; otherwise 'LOW'.",
        # "5) If context is insufficient/contradictory, abstain=true and include 'reason'.",
        "",
        "Task rubrics:"
    ]
    for t in task_list:
        bands = rubric.get(t, {"low":[0.0,0.2],"moderate":[0.2,0.5],"high":[0.5,1.0]})
        lines.append(f"- {t}: low={bands['low']}, moderate={bands['moderate']}, high={bands['high']}")

    user = "\n".join(lines) + "\n\nContext:\n" + ctx_block + "\nTasks: " + ", ".join(task_list)

    messages = [{"role":"system","content":system}, {"role":"user","content":user}]
    try:
        raw = call_ollama(messages, temperature=0.0, top_p=0.9, max_tokens=700)
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": "generation_failed", "detail": str(e)})

    data = _force_json(raw)
    if not isinstance(data, dict) or "tasks" not in data:
        data = {"abstain": True, "reason": "Model output not valid JSON", "raw": raw}

    return {
        "ok": True,
        "query": query,
        "hadm_id": hadm_id,
        "tasks": task_list,
        "result": data
    }

@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    user_msg = next((m.content for m in reversed(req.messages) if m.role == "user"), "").strip()
    if not user_msg:
        return JSONResponse(status_code=400, content={"error": "bad_request", "detail": "No user message found."})

    # (A) meta: counts/size
    if is_meta_count_query(user_msg):
        stats = compute_stats(force=False)
        lines = [
            "Index statistics:",
            f"- Stores: {len(stats['stores'])}",
            f"- Total vectors/chunks: {stats['total_vectors']:,}",
            f"- Total documents: {stats['total_docs']:,}",
        ]
        if "total_unique_hadm" in stats:
            lines.append(f"- Unique admissions (hadm_id): {stats['total_unique_hadm']:,}")
        if "total_unique_subjects" in stats:
            lines.append(f"- Unique subjects: {stats['total_unique_subjects']:,}")
        for s in stats["stores"]:
            uhadm = f", unique hadm={s['unique_hadm']:,}" if s.get("unique_hadm") is not None else ""
            usubj = f", unique subjects={s['unique_subjects']:,}" if s.get("unique_subjects") is not None else ""
            lines.append(f"  • {s['path']}: vectors={s['vectors']:,}, documents={s['documents']:,}{uhadm}{usubj}")
        text = "\n".join(lines)
        return {
            "id": "medimind_v0.4_dev",
            "object": "chat.completion",
            "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    # (B) full dump intent: return raw context directly (no LLM)
    if is_full_dump_query(user_msg):
        hadm_id, subject_id = extract_ids(user_msg)
        if hadm_id or subject_id:
            docs = docs_by_metadata(hadm_id=hadm_id, subject_id=subject_id)
            docs.sort(key=lambda d: (d.metadata.get("hadm_id"), d.metadata.get("subject_id"), d.metadata.get("admittime", "")))
            raw_text, used = build_full_text_from_docs(docs, max_chars=FULL_MAX_CHARS)
        else:
            snips = retrieve_across_stores(user_msg, k=FULL_RETRIEVE_K)
            if DEDUP_BY_TEXT:
                snips = dedup_text(snips)
            raw_text, used = build_full_text_from_snips(snips, max_chars=FULL_MAX_CHARS)

        note = f"\n\n[Full dump: {used} blocks; capped at {FULL_MAX_CHARS:,} chars. For paging, call /v1/rag/full.]\n"
        return {
            "id": "medimind_v0.4_dev",
            "object": "chat.completion",
            "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": raw_text + note}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    # (C) normal RAG: retrieve → pack → call Ollama
    snips = retrieve_across_stores(user_msg, k=RETRIEVE_K)
    if DEDUP_BY_TEXT:
        snips = dedup_text(snips)
    packed = pack_snippets(snips, max_chars=MAX_CONTEXT_CHARS)
    messages = build_messages(user_msg, packed)

    try:
        answer = call_ollama(messages, temperature=req.temperature, top_p=req.top_p, max_tokens=req.max_tokens)
    except Exception as e:
        return JSONResponse(status_code=502, content={"error": "generation_failed", "detail": str(e)})

    if packed:
        src_lines = []
        for s in packed[:10]:
            meta = s.get("meta") or {}
            src_lines.append(f"[{s['idx']}] subj={meta.get('subject_id')}, hadm={meta.get('hadm_id')}, score={round(s['score'], 4)}")
        answer = f"{answer}\n\nSources:\n" + "\n".join(src_lines)

    return {
        "id": "medimind_v0.4_dev",
        "object": "chat.completion",
        "model": req.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


# 1,885,900
# 418,890 + 143,330 + 193,120 + 19,360 + 990,000 +121,200