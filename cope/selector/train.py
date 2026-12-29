"""
Build-time training: fit the per-hardware latency models + the fixed per-(model,method) penalty
table from the profiled data, and serialize everything into artifacts/. Run once to (re)build the
deployable artifacts; the runtime never needs the raw data.

    python -m cope.selector.train \
        --latency  /path/to/combined_table.csv \
        --accuracy /path/to/accuracy_grid_both.csv
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn
from . import specs
from .features import compute_features

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
RESULTS_DIR = os.path.join(HERE, "..", "..", "results", "ablation", "selector")
DEF_LAT = os.path.join(RESULTS_DIR, "combined_table.csv")
DEF_ACC = os.path.join(RESULTS_DIR, "accuracy_grid_both.csv")
MAX_SEQ = 65536


def _hgb():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                         min_samples_leaf=10, random_state=0)


def train(latency_csv: str, accuracy_csv: str, build_date: str = "unknown") -> dict:
    os.makedirs(ART, exist_ok=True)
    # ---- latency: per-hardware HistGB on UNION19 ----
    d = pd.read_csv(latency_csv)
    d = d[(d.seq <= MAX_SEQ) & d.policy_name.isin(specs.COMPRESSION_METHODS)].dropna(subset=["speedup_pct"])
    d = d.rename(columns={"policy_name": "method", "comm": "collective"}).reset_index(drop=True)
    feat = compute_features(d[["hardware", "model", "cp", "collective", "seq", "method"]])
    X = feat[specs.UNION19].astype(float)          # exactly the 19 features, no duplicates
    hw_stats = {}
    for hw in sorted(d.hardware.unique()):
        mask = (d.hardware == hw).values
        m = _hgb().fit(X[mask].values, d.speedup_pct[mask].values)
        joblib.dump(m, os.path.join(ART, f"latency_{hw}.joblib"))
        hw_stats[hw] = dict(n_rows=int(mask.sum()), n_configs=int(
            d[mask].drop_duplicates(["hardware", "collective", "cp", "seq", "model"]).shape[0]))

    # ---- accuracy: fixed per-(model, method) penalty (mean break over RULER+LongBench, seq<=65k) ----
    a = pd.read_csv(accuracy_csv)
    a = a[(a.policy_name.isin(specs.COMPRESSION_METHODS)) & (a.seq > 0) & (a.seq <= MAX_SEQ)
          & a.break_rate.notna()]
    pen = (a.groupby(["model", "policy_name"]).break_rate.mean().reset_index()
           .rename(columns={"policy_name": "method", "break_rate": "penalty"}))
    pen.to_csv(os.path.join(ART, "penalty_table.csv"), index=False)

    meta = dict(
        build_date=build_date, sklearn_version=sklearn.__version__,
        latency_model="HistGradientBoostingRegressor(max_iter=300, lr=0.06, min_samples_leaf=10)",
        latency_features=specs.UNION19, latency_target="speedup_pct (% faster than FullKV)",
        per_hardware=True, hardware=sorted(d.hardware.unique()), hw_stats=hw_stats,
        trained_seq_min=int(d.seq.min()), trained_seq_max=int(d.seq.max()),
        accuracy_penalty="fixed per-(model,method) mean break_rate over RULER+LongBench (seq<=65k)",
        methods=specs.METHODS, models=list(specs.MODELS),
        notes=("Use the penalty to rank methods within a model. "
               "Calibrate absolute break rates on the target workload."))
    json.dump(meta, open(os.path.join(ART, "metadata.json"), "w"), indent=2)
    return meta


def main():
    ap = argparse.ArgumentParser(description="Build cope.selector artifacts from profiled data.")
    ap.add_argument("--latency", default=DEF_LAT)
    ap.add_argument("--accuracy", default=DEF_ACC)
    ap.add_argument("--date", default="unknown", help="build date stamp for metadata")
    args = ap.parse_args()
    meta = train(args.latency, args.accuracy, args.date)
    print("wrote artifacts to", ART)
    print(json.dumps({k: meta[k] for k in ("hardware", "hw_stats", "models")}, indent=2))


if __name__ == "__main__":
    main()
