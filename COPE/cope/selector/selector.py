"""
Runtime KV-cache method selector. Loads the bundled artifacts and, given a deployment context,
returns the recommended method under a chosen objective.

    from cope.selector import KVCacheSelector
    sel = KVCacheSelector.load()
    out = sel.select(hardware="A5000", model="Llama-3.1-8B-Instruct",
                     cp=4, collective="allgather", seq=32768,
                     objective="fast-accurate", weight=0.5)
"""
from __future__ import annotations
import json, os, warnings
import numpy as np
import pandas as pd
import joblib
from . import specs
from .features import compute_features

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ARTIFACTS = os.path.join(HERE, "artifacts")
EPS = 1e-9


class KVCacheSelector:
    def __init__(self, latency_models, penalty, metadata):
        self.latency_models = latency_models            # {hardware: fitted regressor}
        self._penalty = {(r.model, r.method): float(r.penalty) for r in penalty.itertuples()}
        self._penalty_model_mean = penalty.groupby("model").penalty.mean().to_dict()
        self.metadata = metadata

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, artifacts_dir: str = DEFAULT_ARTIFACTS) -> "KVCacheSelector":
        meta = json.load(open(os.path.join(artifacts_dir, "metadata.json")))
        models = {hw: joblib.load(os.path.join(artifacts_dir, f"latency_{hw}.joblib"))
                  for hw in meta["hardware"]}
        penalty = pd.read_csv(os.path.join(artifacts_dir, "penalty_table.csv"))
        return cls(models, penalty, meta)

    # ------------------------------------------------------------------ prediction
    def _penalty_of(self, model, method):
        if method == specs.FULLKV:
            return 0.0
        return self._penalty.get((model, method),
                                 self._penalty_model_mean.get(model, np.nan))

    def predict_candidates(self, hardware, model, cp, collective, seq) -> pd.DataFrame:
        """Per-method predicted speedup ŝ (% vs FullKV) and quality-loss penalty q̂ (break rate)."""
        model = specs.resolve_model(model)
        if hardware not in self.latency_models:
            raise ValueError(f"no latency model for hardware '{hardware}'. "
                             f"Available: {list(self.latency_models)}")
        comp = pd.DataFrame([dict(hardware=hardware, model=model, cp=cp, collective=collective,
                                  seq=seq, method=m) for m in specs.COMPRESSION_METHODS])
        X = compute_features(comp)[specs.UNION19].astype(float).values
        comp["speedup_pct"] = self.latency_models[hardware].predict(X)
        comp["penalty"] = [self._penalty_of(model, m) for m in comp.method]
        full = pd.DataFrame([dict(hardware=hardware, model=model, cp=cp, collective=collective,
                                  seq=seq, method=specs.FULLKV, speedup_pct=0.0, penalty=0.0)])
        return pd.concat([comp, full], ignore_index=True)[["method", "speedup_pct", "penalty"]]

    # ------------------------------------------------------------------ selection
    def select(self, hardware, model, cp, collective, seq, objective="fast-accurate",
               weight: float = 0.5, budget: float | None = None,
               scalarization: str = "weighted", abstain_out_of_range: bool = True) -> dict:
        """Return the recommended method + predictions + ranked candidates.
        objective ∈ {"fastest","accurate","fast-accurate"};
        scalarization (fast-accurate) ∈ {"weighted","chebyshev","eps"}."""
        model = specs.resolve_model(model)
        self._validate(hardware, cp, collective, objective, scalarization, weight, budget)
        smin, smax = self.metadata.get("trained_seq_min", 4096), self.metadata.get("trained_seq_max", 65536)
        out_of_range = seq < smin or seq > smax
        if out_of_range and abstain_out_of_range:
            cand = self.predict_candidates(hardware, model, cp, collective, seq)
            return self._result(specs.FULLKV, cand, objective, scalarization, weight, budget,
                                 note=f"seq {seq} outside trained range [{smin},{smax}] → abstained to FullKV "
                                      f"(tree models do not extrapolate). Pass "
                                      f"abstain_out_of_range=False to force a prediction.")
        if out_of_range:
            warnings.warn(f"seq {seq} outside trained range [{smin},{smax}]; prediction is extrapolated.")

        cand = self.predict_candidates(hardware, model, cp, collective, seq)
        s, q, meth = cand.speedup_pct.values, cand.penalty.values, cand.method.values
        comp = meth != specs.FULLKV

        if objective == "fastest":
            pick = meth[int(np.argmax(s))]
        elif objective == "accurate":                       # least-loss compression method
            idx = np.where(comp)[0]
            pick = meth[idx[int(np.argmin(q[idx]))]]
        elif objective == "fast-accurate":
            pick = self._fast_accurate(s, q, meth, weight, budget, scalarization)
        return self._result(pick, cand, objective, scalarization, weight, budget)

    # ------------------------------------------------------------------ objective internals
    def _fast_accurate(self, s, q, meth, w, budget, scal):
        if scal == "weighted":                              # FullKV-anchored linear
            U = w * (s / 100.0) - (1 - w) * q
            return meth[int(np.argmax(U))]
        if scal == "chebyshev":                             # augmented weighted-Tchebycheff
            S = _norm(s, True); Q = _norm(-q, True); rho = 0.05
            d = np.maximum(w * (1 - S), (1 - w) * (1 - Q)) + rho * (w * (1 - S) + (1 - w) * (1 - Q))
            return meth[int(np.argmin(d))]
        if scal == "eps":                                   # ε-constraint / budget
            if budget is None:
                raise ValueError("scalarization='eps' requires a quality-loss budget (budget=...).")
            feas = np.where(q <= budget + EPS)[0]
            return meth[feas[int(np.argmax(s[feas]))]]      # FullKV (q=0) keeps feas non-empty

    def _result(self, pick, cand, objective, scal, w, budget, note=None):
        row = cand[cand.method == pick].iloc[0]
        ranked = cand.sort_values("speedup_pct", ascending=False).reset_index(drop=True)
        res = dict(selected_method=pick,
                   predicted_speedup_pct=round(float(row.speedup_pct), 3),
                   predicted_quality_loss=round(float(row.penalty), 4),
                   objective=objective,
                   candidates=[dict(method=r.method, speedup_pct=round(float(r.speedup_pct), 3),
                                    quality_loss=round(float(r.penalty), 4))
                               for r in ranked.itertuples()])
        if objective == "fast-accurate":
            res["scalarization"] = scal
            res["weight"] = w if scal in ("weighted", "chebyshev") else None
            res["budget"] = budget if scal == "eps" else None
        if note:
            res["note"] = note
        return res

    # ------------------------------------------------------------------ validation
    @staticmethod
    def _validate(hardware, cp, collective, objective, scal, weight, budget):
        if collective not in specs.COLLECTIVES:
            raise ValueError(f"collective must be one of {specs.COLLECTIVES}")
        if objective not in ("fastest", "accurate", "fast-accurate"):
            raise ValueError("objective must be 'fastest', 'accurate', or 'fast-accurate'")
        if objective == "fast-accurate":
            if scal not in ("weighted", "chebyshev", "eps"):
                raise ValueError("scalarization must be 'weighted', 'chebyshev', or 'eps'")
            if scal in ("weighted", "chebyshev") and not (0.0 <= weight <= 1.0):
                raise ValueError("weight must be in [0,1]")
            if scal == "eps" and (budget is None or budget < 0):
                raise ValueError("eps scalarization needs budget >= 0")


def _norm(x, higher_better=True):
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < EPS:
        return np.full_like(x, 0.5, dtype=float)
    z = (x - lo) / (hi - lo)
    return z if higher_better else 1.0 - z
