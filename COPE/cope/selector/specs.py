"""Hardware specifications, model dimensions and candidate methods for COPE."""
from __future__ import annotations

# Peak throughput, memory and interconnect specifications. H100 uses SXM values.
HARDWARE = {
    "A5000": dict(peak_fp16=111e12, peak_int8=222e12, mem_bw=768e9,  vram=24e9, nvlink=112e9),
    "H100":  dict(peak_fp16=989e12, peak_int8=1979e12, mem_bw=3.35e12, vram=80e9, nvlink=900e9),
}

# ---- model architecture table ----
MODELS = {
    "Llama-3.1-8B-Instruct": dict(n_heads=32, n_kv_heads=8, head_dim=128, n_layers=32,
                                  hidden=4096, ffn_inter=14336, vocab=128256),
    "Qwen2.5-7B-Instruct":   dict(n_heads=28, n_kv_heads=4, head_dim=128, n_layers=28,
                                  hidden=3584, ffn_inter=18944, vocab=152064),
}
# convenience aliases so callers can pass short names
MODEL_ALIASES = {
    "llama": "Llama-3.1-8B-Instruct", "llama3.1": "Llama-3.1-8B-Instruct",
    "llama-3.1-8b": "Llama-3.1-8B-Instruct", "qwen": "Qwen2.5-7B-Instruct",
    "qwen2.5": "Qwen2.5-7B-Instruct", "qwen2.5-7b": "Qwen2.5-7B-Instruct",
}

# ---- action space: the 10 candidate methods (FullKV = no-compression fallback) ----
COMPRESSION_METHODS = ["Quant-cp", "Evict-cp-0.3", "Evict-cp-0.5", "Merge-cp-0.3", "Merge-cp-0.5",
                       "Evict-cp+Q-0.3", "Evict-cp+Q-0.5", "Merge-cp+Q-0.3", "Merge-cp+Q-0.5"]
FULLKV = "FullKV"
METHODS = COMPRESSION_METHODS + [FULLKV]

COLLECTIVES = ["allgather", "alltoall"]
CP_DEGREES = [2, 4, 8]

# Latency features shared across GPU models.
UNION19 = ["chunk_bytes_per_send", "comm_bytes_saved_per_rank", "comm_to_compute_ratio",
           "compressed_kv_bytes", "cp", "cp_x_alltoall", "cr", "critical_path_attn_time_s",
           "depth_compounded_loss", "dropped_tokens", "full_kv_bytes", "is_evict", "is_merge",
           "kv_arithmetic_intensity", "n_kv_heads", "retained_tokens", "t_compute_attn_s",
           "tokens_dropped_per_rank", "tokens_retained_per_rank"]


def resolve_model(name: str) -> str:
    if name in MODELS:
        return name
    key = name.strip().lower()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise KeyError(f"unknown model '{name}'. Known: {list(MODELS)} (or aliases {list(MODEL_ALIASES)})")
