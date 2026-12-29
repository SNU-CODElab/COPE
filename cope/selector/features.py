"""Compute the 19 latency features shared by selector training and inference."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from .specs import HARDWARE, MODELS, UNION19, FULLKV, resolve_model

_CR = re.compile(r"(0\.\d)")


def method_descriptors(method: str) -> dict:
    """Parse a canonical method name into its descriptor flags (matches the training pipeline)."""
    if method == FULLKV:
        return dict(quantized=0, is_evict=0, is_merge=0, is_hybrid=0, cr=1.0, dtype_bytes=2)
    quantized = int(method == "Quant-cp" or "+Q-" in method)
    is_evict = int("Evict-cp" in method)
    is_merge = int("Merge-cp" in method)
    m = _CR.search(method)
    cr = float(m.group(1)) if m else 1.0
    return dict(quantized=quantized, is_evict=is_evict, is_merge=is_merge,
                is_hybrid=int(quantized and (is_evict or is_merge)),
                cr=cr, dtype_bytes=1 if quantized else 2)


def _interconnect_bw_eff_gbps(hardware, cp):
    # H100 NVLink; A5000 NVLink only across a 2-way (cp==2) else PCIe
    return 900.0 if hardware == "H100" else (112.0 if cp == 2 else 32.0)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """df must have columns: hardware, model, cp, collective, seq, method.
    Returns df with the UNION19 feature columns added (float)."""
    d = df.copy()
    d["model"] = d["model"].map(resolve_model)
    # descriptors
    desc = d["method"].map(method_descriptors).apply(pd.Series)
    for c in ("quantized", "is_evict", "is_merge", "is_hybrid", "cr", "dtype_bytes"):
        d[c] = desc[c].astype(float)
    # arch
    for c in ("n_heads", "n_kv_heads", "head_dim", "n_layers", "hidden", "ffn_inter"):
        d[c] = d["model"].map(lambda m, c=c: MODELS[m][c]).astype(float)
    # hardware specs
    for c in ("peak_fp16", "peak_int8", "mem_bw"):
        d[c] = d["hardware"].map(lambda h, c=c: HARDWARE[h][c]).astype(float)
    d["bw_eff"] = [_interconnect_bw_eff_gbps(h, cp) for h, cp in zip(d.hardware, d.cp)]

    seq, cp = d["seq"].astype(float), d["cp"].astype(float)
    prt = seq / cp
    nh, nkv, hd, nl = d.n_heads, d.n_kv_heads, d.head_dim, d.n_layers
    hidden, ffn, cr, dt = d.hidden, d.ffn_inter, d.cr, d.dtype_bytes
    a2a = (d["collective"] == "alltoall").astype(float)
    peak_eff = np.where(d.quantized == 1, d.peak_int8, d.peak_fp16)
    gqa = nh / nkv

    A = 2 * nl * seq ** 2 * nh * hd                                   # attention prefill FLOPs
    P = nl * seq * (4 * hidden * hd * (nh + nkv) + 6 * hidden * ffn)  # proj+FFN FLOPs
    per_rank_kv_bytes = prt * 2 * nkv * hd * dt * nl
    comm_local = prt * nl * (2 * nkv * hd * dt) * cr
    comm_egress = comm_local * (cp - 1) * (a2a / cp + (1 - a2a))
    compute_time = (A + P) / cp / peak_eff
    comm_time = comm_egress / (d["bw_eff"] * 1e9)

    # ---- the UNION19 features ----
    d["cp"] = cp
    d["cr"] = cr
    d["is_evict"] = d["is_evict"]
    d["is_merge"] = d["is_merge"]
    d["n_kv_heads"] = nkv
    d["dropped_tokens"] = seq * (1 - cr)
    d["retained_tokens"] = seq * cr
    d["tokens_dropped_per_rank"] = prt * (1 - cr)
    d["tokens_retained_per_rank"] = prt * cr
    d["cp_x_alltoall"] = cp * a2a
    d["full_kv_bytes"] = 2 * seq * nkv * hd * 2 * nl
    d["compressed_kv_bytes"] = 2 * seq * nkv * hd * dt * nl * cr
    d["kv_arithmetic_intensity"] = 2 * gqa * prt / dt
    d["depth_compounded_loss"] = nl * (1 - cr * (dt / 2.0))
    d["chunk_bytes_per_send"] = np.where(a2a == 1, per_rank_kv_bytes / cp, per_rank_kv_bytes)
    d["comm_bytes_saved_per_rank"] = comm_egress * (2.0 / (cr * dt) - 1)
    d["critical_path_attn_time_s"] = A * (2 - 1 / cp) / (cp * d["peak_fp16"])
    d["t_compute_attn_s"] = (4 * nl * nh * hd * prt * (cr * seq)) / peak_eff
    d["comm_to_compute_ratio"] = comm_time / compute_time
    return d


def feature_matrix(df: pd.DataFrame) -> np.ndarray:
    return compute_features(df)[UNION19].astype(float).values
