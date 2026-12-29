# Shared CP+TP inference utilities.

import os
import warnings
from typing import Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from torch.distributed.tensor.experimental import context_parallel as _default_context_parallel

from cope.utils import comm_metrics as cm

DEFAULT_EVICT_ANCHOR_TOKENS = 128
DEFAULT_EVICT_WINDOW_TOKENS = 512

# Module-level context_parallel function — overridable for GQA patch.
_context_parallel_fn = _default_context_parallel


def set_context_parallel(fn) -> None:
    """Override the context_parallel function used during prefill (e.g. GQA patch)."""
    global _context_parallel_fn
    _context_parallel_fn = fn


# ---------------------------------------------------------------------------
# Tensor parallelism
# ---------------------------------------------------------------------------

def apply_model_tp(model, tp_mesh):
    """Apply tensor parallelism to a standard HF causal LM (Qwen, Llama, etc.)."""
    try:
        n_layers = len(model.model.layers)
    except Exception as e:
        raise RuntimeError(f"Failed to get number of layers: {e}")

    spec = {}
    for i in range(n_layers):
        base = f"model.layers.{i}"
        for name in ("q_proj", "k_proj", "v_proj"):
            spec[f"{base}.self_attn.{name}"] = ColwiseParallel()
        attn = model.model.layers[i].self_attn
        if hasattr(attn, "o_proj"):
            spec[f"{base}.self_attn.o_proj"] = RowwiseParallel()
        elif hasattr(attn, "out_proj"):
            spec[f"{base}.self_attn.out_proj"] = RowwiseParallel()
        mlp = model.model.layers[i].mlp
        if hasattr(mlp, "gate_proj"):
            spec[f"{base}.mlp.gate_proj"] = ColwiseParallel()
        if hasattr(mlp, "up_proj"):
            spec[f"{base}.mlp.up_proj"] = ColwiseParallel()
        if hasattr(mlp, "down_proj"):
            spec[f"{base}.mlp.down_proj"] = RowwiseParallel()

    return parallelize_module(model, tp_mesh, spec)


# ---------------------------------------------------------------------------
# KV cache rotation: CP → TP
# ---------------------------------------------------------------------------

def _wrap_legacy_as_cache(legacy):
    from transformers.cache_utils import Cache, DynamicCache
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy)
    if hasattr(Cache, "from_legacy_cache"):
        return Cache.from_legacy_cache(legacy)
    raise RuntimeError("Cannot convert legacy cache")


def _infer_concat_dim_for_kv(k: torch.Tensor, cp_size: int, seq_len: Optional[int]) -> int:
    if k.ndim >= 3:
        if seq_len is not None and k.shape[2] * cp_size == seq_len:
            return 2
        return 2
    return max(0, k.ndim - 1)


def rotate_kv_cache_from_cp_to_tp(
    past_kv,
    cp_mesh,
    tp_mesh,
    method: str = "allgather",
    *,
    seq_len: Optional[int] = None,
):
    """All-gather CP KV shards into a single replicated cache for TP decode."""
    if past_kv is None:
        return None

    input_was_cache = False
    if hasattr(past_kv, "to_legacy_cache"):
        try:
            legacy = past_kv.to_legacy_cache()
            input_was_cache = True
        except Exception:
            legacy = past_kv
    else:
        legacy = past_kv

    if cp_mesh.mesh.shape[0] == 1:
        return past_kv if input_was_cache else _wrap_legacy_as_cache(legacy)

    try:
        cp_pg = cp_mesh.get_group()
    except Exception:
        cp_pg = None

    if cp_pg is None:
        if dist.get_rank() == 0:
            print("[WARNING] CP process group not available, skipping KV rotation")
        return _wrap_legacy_as_cache(legacy)

    if method not in ["allgather", "alltoall"]:
        if dist.get_rank() == 0:
            print(f"[WARNING] Unsupported rotation method '{method}', skipping KV rotation")
        return _wrap_legacy_as_cache(legacy)

    cp_size = cp_mesh.mesh.shape[0]
    rank = dist.get_rank()
    debug = os.environ.get("LONGBENCH_DEBUG", "0") == "1"

    if rank == 0 and debug:
        print(f"[CP→TP] Converting KV cache (method={method}, cp_size={cp_size})")

    new_legacy = []
    for lv in legacy:
        if isinstance(lv, (list, tuple)) and len(lv) >= 2 and torch.is_tensor(lv[0]) and torch.is_tensor(lv[1]):
            k, v = lv[0], lv[1]
            if hasattr(k, "to_local"):
                k = k.to_local()
            if hasattr(v, "to_local"):
                v = v.to_local()
            if not k.is_contiguous():
                k = k.contiguous()
            if not v.is_contiguous():
                v = v.contiguous()

            try:
                concat_dim = _infer_concat_dim_for_kv(k, cp_size, seq_len)
                if rank == 0 and seq_len is not None:
                    matching = [d for d, sz in enumerate(k.shape) if sz * cp_size == seq_len]
                    if len(matching) > 1:
                        print(f"[WARNING] Multiple dims match seq_len: {matching}, k={k.shape}, using dim={concat_dim}")
            except Exception as e:
                if rank == 0:
                    print(f"[WARNING] Failed to infer concat_dim: {e}, defaulting to 2")
                concat_dim = 2

            k_g = [torch.empty_like(k) for _ in range(cp_size)]
            v_g = [torch.empty_like(v) for _ in range(cp_size)]
            dist.all_gather(k_g, k, group=cp_pg)
            dist.all_gather(v_g, v, group=cp_pg)
            k_cat = torch.cat(k_g, dim=concat_dim)
            v_cat = torch.cat(v_g, dim=concat_dim)
            if hasattr(k_cat, "to_local"):
                k_cat = k_cat.to_local()
            if hasattr(v_cat, "to_local"):
                v_cat = v_cat.to_local()

            if rank == 0 and debug:
                print(f"[CP→TP] Layer KV: {k.shape} → {k_cat.shape} (concat_dim={concat_dim})")

            if len(lv) == 2:
                new_legacy.append((k_cat, v_cat))
            else:
                tmp = list(lv)
                tmp[0], tmp[1] = k_cat, v_cat
                new_legacy.append(tuple(tmp))
        else:
            new_legacy.append(lv)

    return _wrap_legacy_as_cache(new_legacy)


# ---------------------------------------------------------------------------
# Main inference loop: CP prefill + KV rotation + TP decode
# ---------------------------------------------------------------------------

def run_inference_with_optimization(
    model,
    tokenizer,
    prompt: str,
    cp_mesh,
    tp_mesh,
    device,
    optimization: str,
    rank: int,
    keep_ratio: float = 0.7,
    quant_transform=None,
    recomp_transform=None,
    merge_transform=None,
    press_transform=None,
    max_length: int = 32768,
    max_new_tokens: int = 128,
    rotate_method: str = "allgather",
    eviction_scope: str = "pre_shard",
    compression_ratio: float = 0.5,
    num_sinks: int = 128,
    leverage_type: str = "kv_product",
    use_local_approximation: bool = True,
    use_random_leverage: bool = False,
) -> Tuple[str, float, float]:
    """CP prefill with optimization + KV rotation to TP + TP decode.

    Returns (generated_text, kv_mb, comm_mb).
    """
    # Tokenize with middle truncation
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        input_ids = tokenizer.encode(prompt)
    if rank == 0:
        print(f"[INPUT] max_length={max_length} original_len={len(input_ids)}")

    if len(input_ids) > max_length:
        half = max_length // 2
        original_len = len(input_ids)
        input_ids = input_ids[:half] + input_ids[-half:]
        truncated_len = len(input_ids)
        prompt = tokenizer.decode(input_ids, skip_special_tokens=True)
        input_ids = tokenizer.encode(prompt)
        final_len = len(input_ids)
        if rank == 0:
            print(f"Truncation: {original_len} -> {truncated_len} -> {final_len} tokens")

    if len(input_ids) == 0:
        input_ids = tokenizer.encode("What is the answer?")
        if rank == 0:
            print(f"Empty sequence detected, using minimal prompt: {len(input_ids)} tokens")

    input_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)

    if rank == 0:
        print(f"Final tensor shape: {input_ids.shape}")

    original_seq_len_before_trunc = input_ids.size(1)
    original_position_ids = torch.arange(0, input_ids.size(1), dtype=torch.long, device=device).unsqueeze(0)

    position_ids = original_position_ids

    original_seq_len = input_ids.size(1)

    # Pad to CP * 2 boundary
    cp_size = cp_mesh.mesh.shape[0]
    B, T = input_ids.size()
    rem = T % (cp_size * 2)
    pad_left = 0
    if rem != 0:
        pad_left = (cp_size * 2) - rem
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        pad_ids  = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
        pad_mask = torch.zeros((B, pad_left), dtype=attention_mask.dtype, device=device)
        pad_pos  = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)
        position_ids = position_ids + pad_left
        input_ids     = torch.cat([pad_ids, input_ids], dim=1).contiguous()
        attention_mask = torch.cat([pad_mask, attention_mask], dim=1).contiguous()
        position_ids   = torch.cat([pad_pos, position_ids], dim=1).contiguous()
        if rank == 0:
            print(f"Padded: {pad_left} tokens at start")

    context_length = T

    cm.reset_comm()

    if quant_transform is not None and quant_transform.scaling_mode == "global":
        quant_transform.reset_global_scales()

    debug = os.environ.get("LONGBENCH_DEBUG", "0") == "1"
    if rank == 0 and debug:
        print(f"[PREFILL-DEBUG] Starting prefill: {optimization}, input={input_ids.shape}")

    _PRESS_BASED_OPTS = {
        "knorm_press", "cur_press", "cur_press_key", "cur_press_value", "lagkv_press",
        "ea_press", "quest_press", "knorm_qa_press", "cur_qa_press", "lagkv_qa_press",
        "qaware_press", "qaware_lagkv_hybrid",
        "knorm_int8_hybrid", "knorm_int4_hybrid", "knorm_int2_hybrid",
        "cur_int8_hybrid",   "cur_int4_hybrid",   "cur_int2_hybrid",
        "lagkv_int8_hybrid", "lagkv_int4_hybrid", "lagkv_int2_hybrid",
        "knorm_kaav_hybrid", "cur_kaav_hybrid",   "lagkv_kaav_hybrid",
        "lagkv_tiered_hybrid", "merge_quant_hybrid",
    }

    with torch.no_grad():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            with _context_parallel_fn(
                cp_mesh,
                buffers=(input_ids.contiguous(), position_ids.contiguous()),
                buffer_seq_dims=(1, 1),
            ):
                prefill_input_ids    = input_ids
                prefill_position_ids = position_ids

                if optimization == "baseline":
                    with cm.kv_phase():
                        outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)
                elif optimization == "quant":
                    if quant_transform is None:
                        raise ValueError("quant_transform required for quant optimization")
                    if rotate_method == "alltoall":
                        with cm.kv_phase():
                            outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)
                    else:
                        from cope.utils.comm_transform import apply_transform
                        with cm.kv_phase(), apply_transform(quant_transform):
                            outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)
                elif optimization in {"merge_simple", "merge_kv"}:
                    if merge_transform is None:
                        raise ValueError(f"merge_transform required for {optimization} optimization")
                    with cm.kv_phase():
                        outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)
                elif optimization in _PRESS_BASED_OPTS:
                    if press_transform is None:
                        raise ValueError("press_transform required for press optimization")
                    with cm.kv_phase():
                        outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)
                else:
                    raise ValueError(f"Unknown optimization: {optimization}")

    # Communication metrics
    local_comm = cm.get_comm_tensor(device)
    bytes_tensor = local_comm[[0, 2]].clone()
    dist.all_reduce(bytes_tensor, op=dist.ReduceOp.SUM)
    kv_bytes_sum, comm_bytes_sum = bytes_tensor.tolist()

    # KV sequence length for rotation
    if outputs.past_key_values:
        per_rank_seq_len = outputs.past_key_values[0][0].size(2)
        total_kv_seq_len = per_rank_seq_len * cp_size
    else:
        total_kv_seq_len = input_ids.size(1)

    if optimization in {"merge_simple", "merge_kv"} and merge_transform is not None:
        merge_transform.suspend_for_decode()
    if optimization in _PRESS_BASED_OPTS and press_transform is not None:
        press_transform.suspend_for_decode()

    try:
        rotated_past = rotate_kv_cache_from_cp_to_tp(
            outputs.past_key_values,
            cp_mesh,
            tp_mesh,
            method=rotate_method,
            seq_len=total_kv_seq_len,
        )
    finally:
        if optimization in {"merge_simple", "merge_kv"} and merge_transform is not None:
            merge_transform.ensure_active()
        if optimization in _PRESS_BASED_OPTS and press_transform is not None:
            press_transform.ensure_active()

    if optimization in _PRESS_BASED_OPTS and rank == 0:
        print("[PRESS] Disabled for TP decode")

    # TP decode
    with torch.no_grad():
        if rotated_past is None:
            if rank == 0:
                print("WARNING: No KV cache found")
            rotated_past = outputs.past_key_values

        last_prefill_position = position_ids[0, -1].item()
        start_position = last_prefill_position + 1

        if rank == 0:
            cache_seq_len = rotated_past[0][0].size(2)
            print(f"{optimization.upper()} mode - Manual TP decoding:")
            print(f"  Cache seq len: {cache_seq_len} | Starting decode at position: {start_position}")
            print(f"  Generating {max_new_tokens} new tokens...")

        next_token_id = input_ids[:, -1:].contiguous()
        generated_tokens_list = []
        current_past = rotated_past
        force_greedy = os.environ.get("LONGBENCH_FORCE_GREEDY", "0") == "1"
        decode_debug_steps = int(os.environ.get("LONGBENCH_DECODE_DEBUG_STEPS", "3"))

        for step in range(max_new_tokens):
            current_position = start_position + step
            position_ids_decode = torch.tensor([[current_position]], dtype=torch.long, device=device)
            outputs_decode = model(
                input_ids=next_token_id,
                position_ids=position_ids_decode,
                past_key_values=current_past,
                use_cache=True,
            )
            next_token_logits = outputs_decode.logits[:, -1, :]
            force_greedy = os.environ.get("LONGBENCH_FORCE_GREEDY", "0") == "1"
            if force_greedy:
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                temperature = 0.1
                next_token_logits = next_token_logits / temperature
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

            if debug and rank == 0 and step < decode_debug_steps:
                topk = torch.topk(next_token_logits, k=min(5, next_token_logits.size(-1)), dim=-1)
                print(f"[DECODE-DEBUG][step={step}] top_ids={topk.indices[0].tolist()} chosen={next_token_id.item()}")

            # VT_DEBUG_LOGITS: print detailed first-token logits for VT analysis
            if rank == 0 and step == 0:
                vt_debug_spec = os.environ.get("VT_DEBUG_LOGITS", "")
                if vt_debug_spec:
                    # Format: "TARGET:VAR1,VAR2,...;ICL:VAR1,VAR2,..."
                    import re as _re
                    target_vars, icl_vars = [], []
                    for part in vt_debug_spec.split(";"):
                        if part.startswith("TARGET:"):
                            target_vars = [v.strip() for v in part[7:].split(",") if v.strip()]
                        elif part.startswith("ICL:"):
                            icl_vars = [v.strip() for v in part[4:].split(",") if v.strip()]
                    def _var_tid(v):
                        t = tokenizer.encode(f" {v}", add_special_tokens=False)
                        return t[0] if t else None
                    target_tids = {v: _var_tid(v) for v in target_vars if _var_tid(v)}
                    icl_tids    = {v: _var_tid(v) for v in icl_vars  if _var_tid(v)}
                    label = os.environ.get("VT_DEBUG_LABEL", "?")
                    top_k = int(os.environ.get("VT_DEBUG_TOPK", "15"))
                    topk  = torch.topk(next_token_logits, k=min(top_k, next_token_logits.size(-1)), dim=-1)
                    print(f"\n{'='*60}")
                    print(f"[VT-LOGIT-DEBUG] label={label}  step=0")
                    print(f"  Top-{top_k} first-token predictions:")
                    for sc, idx_ in zip(topk.values[0].tolist(), topk.indices[0].tolist()):
                        tag = ""
                        if idx_ in target_tids.values(): tag = " ← TARGET"
                        elif idx_ in icl_tids.values():  tag = " ← ICL_DEMO"
                        tok_str = repr(tokenizer.decode([idx_]))
                        print(f"    {tok_str:25s}  {sc:8.3f}{tag}")
                    print(f"  Target logits: { {v: f'{next_token_logits[0,t].item():.3f}' for v,t in target_tids.items()} }")
                    print(f"  ICL    logits: { {v: f'{next_token_logits[0,t].item():.3f}' for v,t in icl_tids.items()} }")
                    max_t = max((next_token_logits[0,t].item() for t in target_tids.values()), default=-999)
                    max_i = max((next_token_logits[0,t].item() for t in icl_tids.values()),    default=-999)
                    print(f"  max_target={max_t:.3f}  max_icl={max_i:.3f}  "
                          f"target_wins={'YES ✓' if max_t > max_i else 'NO ✗'}")
                    print(flush=True)

            if next_token_id.item() == tokenizer.eos_token_id:
                break
            generated_tokens_list.append(next_token_id.item())
            current_past = outputs_decode.past_key_values

        generated_text = tokenizer.decode(generated_tokens_list, skip_special_tokens=True)

    return generated_text, kv_bytes_sum / 1e6, comm_bytes_sum / 1e6
