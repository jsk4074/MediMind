# risk_predictor.py
from __future__ import annotations
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Tuple

import json
import joblib
import numpy as np
import pandas as pd

@dataclass
class TaskConfig:
    name: str
    model_path: Path
    threshold: float = 0.5         # decision threshold
    calibrated: bool = False       # set True if you saved a calibrated model
    description: str = ""          # human label

class RiskPredictor:
    """
    Generic multi-task tabular predictor for MIMIC-IV admissions.
    - Loads a shared feature store: feats_by_hadm.parquet (wide table), feature_columns.json
    - Loads any number of sklearn/xgboost models keyed by task names.
    - Provides predict(task, hadm_id) and predict_many(tasks, hadm_id).
    """
    def __init__(
        self,
        model_dir: Path = Path("models"),
        feats_path: Optional[Path] = None,
        feat_cols_path: Optional[Path] = None,
        defaults: Optional[Dict[str, Any]] = None,
    ):
        self.model_dir = Path(model_dir)
        self.tasks: Dict[str, TaskConfig] = {}
        self.models: Dict[str, Any] = {}

        # feature artifacts
        self.feats_path = feats_path or (self.model_dir / "feats_by_hadm.parquet")
        self.feat_cols_path = feat_cols_path or (self.model_dir / "feature_columns.json")
        self.feat_cols: List[str] = []
        self.feats_df: pd.DataFrame = pd.DataFrame()

        # defaults for thresholds/descriptions
        self.defaults = defaults or {}
        self._load_features()
        self._autodiscover_tasks()

    # ----------------- public API -----------------
    def list_tasks(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: {
                "threshold": cfg.threshold,
                "calibrated": cfg.calibrated,
                "model_path": str(cfg.model_path),
                "description": cfg.description,
            }
            for name, cfg in self.tasks.items()
        }

    def predict(self, task: str, hadm_id: int) -> Dict[str, Any]:
        """Return probability + decision for one task."""
        if task not in self.tasks:
            raise ValueError(f"Unknown task '{task}'. Available: {sorted(self.tasks)}")
        cfg = self.tasks[task]
        model = self.models[task]
        X = self._row_for_hadm(hadm_id)
        if X is None:
            raise KeyError(f"No features for hadm_id={hadm_id}")
        p = float(model.predict_proba(X)[:, 1][0]) if hasattr(model, "predict_proba") else float(model.predict(X)[0])
        decision = "HIGH" if p >= cfg.threshold else "LOW"
        return {"task": task, "prob": p, "decision": decision, "threshold": cfg.threshold}

    def predict_many(self, tasks: List[str], hadm_id: int) -> Dict[str, Any]:
        out = {}
        for t in tasks:
            out[t] = self.predict(t, hadm_id)
        return out

    # ----------------- internals -----------------
    def _load_features(self):
        if not self.feats_path.exists() or not self.feat_cols_path.exists():
            # allow lazy; but predict() will fail if missing
            return
        self.feats_df = pd.read_parquet(self.feats_path)
        self.feat_cols = json.load(open(self.feat_cols_path))
        # ensure float dtype; leave NaNs for impute
        for c in self.feat_cols:
            if c in self.feats_df.columns:
                self.feats_df[c] = pd.to_numeric(self.feats_df[c], errors="coerce")

    def _row_for_hadm(self, hadm_id: int) -> Optional[pd.DataFrame]:
        if self.feats_df.empty or not self.feat_cols:
            return None
        row = self.feats_df[self.feats_df["hadm_id"] == hadm_id]
        if row.empty:
            return None
        X = row[self.feat_cols].copy()
        # simple impute to match training
        X = X.fillna(X.median(numeric_only=True))
        return X.astype(float)

    def _autodiscover_tasks(self):
        """Load any '<name>_xgb.pkl' or '<name>.pkl' and attach thresholds from env/defaults."""
        if not self.model_dir.exists():
            return
        # candidates: <name>_xgb.pkl or <name>.pkl
        pkl_files = list(self.model_dir.glob("*.pkl"))
        for p in pkl_files:
            stem = p.stem
            # heuristics: risk_death_xgb.pkl -> 'death'; risk_icu_xgb.pkl -> 'icu'
            name = stem
            for tag in ["_xgb", "_lgbm", "_rf", "_clf", "_model"]:
                if name.endswith(tag):
                    name = name[: -len(tag)]
            if name.startswith("risk_"):
                name = name[len("risk_") :]

            # env thresholds: e.g., RISK_THRESH_DEATH=0.25
            env_key = f"RISK_THRESH_{name.upper()}"
            thr = float(os.getenv(env_key, self.defaults.get(name, {}).get("threshold", 0.5)))
            desc = self.defaults.get(name, {}).get("description", name)

            cfg = TaskConfig(name=name, model_path=p, threshold=thr, calibrated=False, description=desc)
            try:
                model = joblib.load(p)
                # simple signature check
                _ = getattr(model, "predict", None)
            except Exception:
                continue
            self.tasks[name] = cfg
            self.models[name] = model

    # ----------------- convenience -----------------
    def best_threshold_at_precision(self, task: str, precision: float) -> float:
        """(Optional) compute a threshold offline and set it here; stub kept for API symmetry."""
        # You’d compute on a validation set and then set self.tasks[task].threshold
        return self.tasks[task].threshold
