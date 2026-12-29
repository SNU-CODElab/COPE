#!/usr/bin/env python3
"""Evaluate COPE on LongBench v2 with context-parallel prefill and tensor-parallel decode.

Adapted from the official LongBench prediction script. Set LONGBENCH_DEBUG=1
for detailed inference logs."""

import os
import sys
import json
import argparse
import time
import re
import math
from datetime import timedelta
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

COPE_ROOT = Path(os.environ.get("COPE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(COPE_ROOT))

from cope.utils import comm_metrics as cm
from cope.methods import quantcp as quant
from cope.methods import evictcp
from cope.methods import evictcp_quantcp_hybrid
from cope.methods import mergecp
from cope.methods import mergecp_quantcp_hybrid
from cope.utils import fc as fcwrap
from torch.distributed.device_mesh import init_device_mesh

quant_mod = quant
HYBRID_MODES = set()
PRESS_MODES = {"lagkv_press", "lagkv_int8_hybrid", "merge_kv_allgpu", "merge_quant_allgpu_hybrid"}

# Default eviction parameters
DEFAULT_EVICT_ANCHOR_TOKENS = 128
DEFAULT_EVICT_WINDOW_TOKENS = 512


def select_optimization_modules(rotate_method: str = "allgather"):
    """Use the statically imported transforms for both rotation methods."""
    pass


def _compute_eviction_params_from_ratio(
    seq_len: int,
    keep_ratio: float,
    cp_size: int,
    anchor_tokens: int = DEFAULT_EVICT_ANCHOR_TOKENS,
) -> tuple[int, int, int]:
    """
    Compute (anchor_tokens, window_size, fixed_keep) from keep_ratio.

    Each rank keeps the same token count after CP sharding.

    Args:
        seq_len: Full sequence length (before CP sharding)
        keep_ratio: Fraction of tokens to keep (e.g., 0.99 = keep 99%)
        cp_size: Context parallelism size (number of ranks)
        anchor_tokens: Number of anchor tokens to keep per-rank

    Returns:
        (anchor, window, fixed_keep): All values are PER-RANK
    """
    seq_len = max(1, int(seq_len))

    # Compute total tokens to keep across all ranks
    total_keep = max(64 * cp_size, int(math.ceil(seq_len * keep_ratio)))

    # Divide by cp_size to get PER-RANK fixed_keep
    fixed_keep_per_rank = max(64, total_keep // cp_size)

    # Distribute per-rank keep between anchors and window
    anchor = min(anchor_tokens, fixed_keep_per_rank)
    window = max(0, fixed_keep_per_rank - anchor)

    return anchor, window, fixed_keep_per_rank
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method
from torch.nn.attention import sdpa_kernel, SDPBackend

# Enable communication patching
fcwrap.enable_comm_patch()


def _init_debug_enabled() -> bool:
    return os.environ.get("LONGBENCH_INIT_DEBUG", "0") == "1" or os.environ.get("LONGBENCH_DEBUG", "0") == "1"


def _init_log(msg: str) -> None:
    if _init_debug_enabled():
        print(f"[INIT-DEBUG][pid={os.getpid()}] {msg}", flush=True)

# Try to import TP support
try:
    from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
    _TP_PARALLEL_AVAILABLE = True
except Exception:
    _TP_PARALLEL_AVAILABLE = False

# ========================= Model Configuration =========================
def load_model_config():
    """Load model configuration from official LongBench files."""
    config_paths = [
        'config/model2path.json',
        'LongBench/config/model2path.json',
        os.path.join(os.path.dirname(__file__), 'config/model2path.json'),
    ]
    
    maxlen_paths = [
        'config/model2maxlen.json',
        'LongBench/config/model2maxlen.json', 
        os.path.join(os.path.dirname(__file__), 'config/model2maxlen.json'),
    ]
    
    model_map = None
    maxlen_map = None
    
    for config_path in config_paths:
        if os.path.exists(config_path):
            model_map = json.load(open(config_path, encoding='utf-8'))
            break
    
    for maxlen_path in maxlen_paths:
        if os.path.exists(maxlen_path):
            maxlen_map = json.load(open(maxlen_path, encoding='utf-8'))
            break
    
    return model_map, maxlen_map

# ========================= TP Sharding for Qwen2 =========================
def apply_model_tp(model, tp_mesh):
    """Apply tensor parallelism (works for Qwen, Llama, etc.)."""
    try:
        n_layers = len(model.model.layers)
    except Exception as e:
        raise RuntimeError(f"Failed to get number of layers: {e}")
    
    spec = {}
    for i in range(n_layers):
        base = f"model.layers.{i}"
        # Self-attention projections
        for name in ("q_proj", "k_proj", "v_proj"):
            spec[f"{base}.self_attn.{name}"] = ColwiseParallel()
        
        # Output projection
        attn = model.model.layers[i].self_attn
        if hasattr(attn, "o_proj"):
            spec[f"{base}.self_attn.o_proj"] = RowwiseParallel()
        elif hasattr(attn, "out_proj"):
            spec[f"{base}.self_attn.out_proj"] = RowwiseParallel()
        
        # MLP
        mlp = model.model.layers[i].mlp
        if hasattr(mlp, "gate_proj"):
            spec[f"{base}.mlp.gate_proj"] = ColwiseParallel()
        if hasattr(mlp, "up_proj"):
            spec[f"{base}.mlp.up_proj"] = ColwiseParallel()
        if hasattr(mlp, "down_proj"):
            spec[f"{base}.mlp.down_proj"] = RowwiseParallel()
    
    model = parallelize_module(model, tp_mesh, spec)
    return model

# ========================= KV Cache Rotation (CP -> TP) =========================
def _wrap_legacy_as_cache(legacy):
    """Wrap legacy KV cache format."""
    from transformers.cache_utils import Cache, DynamicCache
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy)
    if hasattr(Cache, "from_legacy_cache"):
        return Cache.from_legacy_cache(legacy)
    raise RuntimeError("Cannot convert legacy cache")

def _infer_concat_dim_for_kv(k: torch.Tensor, cp_size: int, seq_len: Optional[int]) -> int:
    """Infer which dimension to concatenate for KV tensors."""
    # For KV tensors, dimension 2 is always the sequence dimension
    # Prefer dimension 2 even if other dimensions match seq_len
    if k.ndim >= 3:
        # Check if dimension 2 matches (most common case)
        if seq_len is not None and k.shape[2] * cp_size == seq_len:
            return 2
        # Fall back to dimension 2 as default for sequence dimension
        return 2
    return max(0, k.ndim - 1)

def rotate_kv_cache_from_cp_to_tp(
    past_kv, cp_mesh, tp_mesh, method: str = "allgather", *, seq_len: Optional[int] = None,
):
    """Rotate KV cache from CP to TP for decode phase.
    
    After prefill with CP, gather all KV chunks from CP ranks and convert to TP-replicated format.
    This enables TP-only decode (no CP rotation during decode).
    
    Supports both allgather and alltoall rotation methods.
    """
    if past_kv is None:
        return None
    
    # Handle cache format
    input_was_cache = False
    if hasattr(past_kv, "to_legacy_cache"):
        try:
            legacy = past_kv.to_legacy_cache()
            input_was_cache = True
        except Exception:
            legacy = past_kv
    else:
        legacy = past_kv
    
    # No rotation needed if CP=1
    if cp_mesh.mesh.shape[0] == 1:
        return past_kv if input_was_cache else _wrap_legacy_as_cache(legacy)
    
    try:
        cp_pg = cp_mesh.get_group()
    except Exception:
        cp_pg = None
    
    # CP process group is required for rotation
    if cp_pg is None:
        if dist.get_rank() == 0:
            print("[WARNING] CP process group not available, skipping KV rotation")
        return _wrap_legacy_as_cache(legacy)
    
    # Support both allgather and alltoall methods
    if method not in ["allgather", "alltoall"]:
        if dist.get_rank() == 0:
            print(f"[WARNING] Unsupported rotation method '{method}', skipping KV rotation")
        return _wrap_legacy_as_cache(legacy)
    
    cp_size = cp_mesh.mesh.shape[0]
    rank = dist.get_rank()
    
   
    if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
        print(f"[CP→TP] Converting KV cache from CP to TP (method={method}, cp_size={cp_size})")
    
    new_legacy = []
    
    for lv in legacy:
        if isinstance(lv, (list, tuple)) and len(lv) >= 2 and torch.is_tensor(lv[0]) and torch.is_tensor(lv[1]):
            k, v = lv[0], lv[1]
            
            # Convert DTensors to regular tensors to disable CP dispatcher
            # DTensors would route decode attention through the CP dispatcher.
            if hasattr(k, 'to_local'):
                k = k.to_local()
            if hasattr(v, 'to_local'):
                v = v.to_local()
            
            # Ensure K and V are contiguous before all_gather
            if not k.is_contiguous():
                k = k.contiguous()
            if not v.is_contiguous():
                v = v.contiguous()
            
            # Determine concat dimension
            try:
                concat_dim = _infer_concat_dim_for_kv(k, cp_size, seq_len)
                # Check for ambiguous sequence dimensions.
                if dist.get_rank() == 0 and seq_len is not None:
                    matching_dims = [d for d, sz in enumerate(k.shape) if sz * cp_size == seq_len]
                    if len(matching_dims) > 1:
                        print(f"[WARNING] Multiple dimensions match seq_len: {matching_dims}, k.shape={k.shape}, "
                              f"cp_size={cp_size}, seq_len={seq_len}, using dim={concat_dim}")
            except Exception as e:
                if dist.get_rank() == 0:
                    print(f"[WARNING] Failed to infer concat_dim: {e}, defaulting to 2")
                concat_dim = 2
            
            # All-gather K and V across CP group
            k_g = [torch.empty_like(k) for _ in range(cp_size)]
            v_g = [torch.empty_like(v) for _ in range(cp_size)]
            dist.all_gather(k_g, k, group=cp_pg)
            dist.all_gather(v_g, v, group=cp_pg)
            
            # Concatenate
            k_cat = torch.cat(k_g, dim=concat_dim)
            v_cat = torch.cat(v_g, dim=concat_dim)
            
            # Ensure concatenated tensors are regular tensors (not DTensors)
            if hasattr(k_cat, 'to_local'):
                k_cat = k_cat.to_local()
            if hasattr(v_cat, 'to_local'):
                v_cat = v_cat.to_local()
            
           
            if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
                is_dtensor = hasattr(k_cat, 'to_local') or 'DTensor' in str(type(k_cat))
                print(f"[CP→TP] Layer KV: {k.shape} → {k_cat.shape} (concat_dim={concat_dim}, is_DTensor={is_dtensor})")
            
            if len(lv) == 2:
                new_legacy.append((k_cat, v_cat))
            else:
                tmp = list(lv)
                tmp[0] = k_cat
                tmp[1] = v_cat
                new_legacy.append(tuple(tmp))
        else:
            new_legacy.append(lv)
    
    return _wrap_legacy_as_cache(new_legacy)

# ========================= Answer Extraction =========================
def extract_answer(response: str) -> Optional[str]:
    """Extract the multiple-choice answer from the model response."""
    response = response.replace('*', '').strip()
    
    match = re.search(r'The correct answer is \(([A-D])\)', response)
    if match:
        return match.group(1)
    else:
        match = re.search(r'The correct answer is ([A-D])', response)
        if match:
            return match.group(1)
        else:
            return None

def build_prompt(item: Dict, template: str) -> str:
    """Build prompt from LongBench item and template."""
    prompt = template.replace('$DOC$', item['context'].strip())
    prompt = prompt.replace('$Q$', item['question'].strip())
    prompt = prompt.replace('$C_A$', item['choice_A'].strip())
    prompt = prompt.replace('$C_B$', item['choice_B'].strip())
    prompt = prompt.replace('$C_C$', item['choice_C'].strip())
    prompt = prompt.replace('$C_D$', item['choice_D'].strip())
    return prompt

# ========================= Inference with Optimizations =========================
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
    quant_transform: Optional[object] = None,
    hybrid_transform=None,
    recomp_transform: Optional[object] = None,
    press_transform=None,
    compression_ratio: float = 0.5,
    num_sinks: int = 128,
    leverage_type: str = "kv_product",
    lagkv_n_sink: int = 64,
    lagkv_lag_size: int = 128,
    use_local_approximation: bool = True,
    use_random_leverage: bool = False,
    max_length: int = 32768,
    max_new_tokens: int = 128,
    temperature: float = 0.1,
    rotate_method: str = "allgather",
    eviction_scope: str = "pre_shard",
) -> Tuple[str, float, float]:
    """Run inference with specified optimization strategy."""
    select_optimization_modules(rotate_method)

    # Apply middle truncation after tokenization.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        input_ids = tokenizer.encode(prompt)
    if rank == 0:
        print(f"[INPUT] max_length={max_length} original_len={len(input_ids)}")
    
    if len(input_ids) > max_length:
        # Middle truncation: keep first half + last half (same as official LongBench)
        half = max_length // 2
        original_len = len(input_ids)
        input_ids = input_ids[:half] + input_ids[-half:]
        truncated_len = len(input_ids)
        prompt = tokenizer.decode(input_ids, skip_special_tokens=True)
        # Re-encode to ensure consistency
        input_ids = tokenizer.encode(prompt)
        final_len = len(input_ids)
        
        if rank == 0:
            print(f"Truncation: {original_len} -> {truncated_len} -> {final_len} tokens")
    
    # Safety check: ensure we have at least one token
    if len(input_ids) == 0:
        # If truncation resulted in empty sequence, use a minimal prompt
        minimal_prompt = "What is the answer?"
        input_ids = tokenizer.encode(minimal_prompt)
        if rank == 0:
            print(f"Empty sequence detected, using minimal prompt: {len(input_ids)} tokens")
    
    # Convert to tensors
    input_ids = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    
    if rank == 0:
        print(f"Final tensor shape: {input_ids.shape}")
        print(f"Tensor size check: {input_ids.size(1)} tokens")
    
    original_seq_len_before_trunc = input_ids.size(1)
    
    original_position_ids = torch.arange(0, input_ids.size(1), dtype=torch.long, device=device).unsqueeze(0)
    
    position_ids = original_position_ids
    
    original_seq_len = input_ids.size(1)
    
    # Pad to CP size * 2 if needed (PyTorch CP requirement)
    cp_size = cp_mesh.mesh.shape[0]
    B, T = input_ids.size()
    rem = T % (cp_size * 2)
    pad_left = 0
    if rem != 0:
        pad_left = (cp_size * 2) - rem
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        
        pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
        pad_mask = torch.zeros((B, pad_left), dtype=attention_mask.dtype, device=device)
        
        # Reserve position zero for padding.
        pad_pos = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)
        # Offset real sequence positions by pad_left so they don't overlap with padding
        position_ids = position_ids + pad_left
        
        input_ids = torch.cat([pad_ids, input_ids], dim=1).contiguous()
        attention_mask = torch.cat([pad_mask, attention_mask], dim=1).contiguous()
        position_ids = torch.cat([pad_pos, position_ids], dim=1).contiguous()
        
        if rank == 0:
            print(f"Padded: {pad_left} tokens at start, position_ids now [0..{pad_left-1}] (padding) + [{pad_left}..{position_ids.max().item()}] (real)")
    
    # Store context length for later (before padding)
    context_length = T  # Original sequence length before padding

    # Reset communication metrics
    cm.reset_comm()
    
    # Reset recomputation / hybrid layer counters if needed
    if hybrid_transform is not None and hasattr(hybrid_transform, "reset_layer_counter"):
        hybrid_transform.reset_layer_counter()
    if recomp_transform is not None:
        recomp_transform.reset_layer_counter()
        recomp_transform.ensure_active()

    # Reset global scales before each prefill (scales will be computed lazily from actual KV cache)
    if quant_transform is not None and quant_transform.scaling_mode == 'global':
        quant_transform.reset_global_scales()
        # Scales will be computed from actual KV cache tensors during CP (lazy initialization)
        # This gives appropriate scale values matching the actual KV cache magnitudes
        if rank == 0:
            print(f"[PREFILL-DEBUG] Reset global scales - will be computed from actual KV cache during CP")
    if hybrid_transform is not None and hasattr(hybrid_transform, "reset_global_scales"):
        hybrid_transform.reset_global_scales()
    
    if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
        print(f"[PREFILL-DEBUG] Starting prefill phase with optimization: {optimization}")
        print(f"[PREFILL-DEBUG] Input shape: {input_ids.shape}, Position IDs shape: {position_ids.shape}")
    
    # CP Prefill with optimizations
    with torch.no_grad():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            with context_parallel(cp_mesh, 
                                buffers=(input_ids.contiguous(), position_ids.contiguous()),
                                buffer_seq_dims=(1, 1)):
                shard_debug = os.environ.get("LONGBENCH_SHARD_DEBUG", "0") == "1"
                cp_pg = cp_mesh.get_group()

                def _log_cp_shards(tag: str, ids: torch.Tensor, pos: torch.Tensor) -> None:
                    """Log per-CP-rank local shard shapes/ranges (grouped by CP mesh)."""
                    if not shard_debug:
                        return
                    local_len = int(ids.size(1))
                    if pos is not None and pos.numel() > 0:
                        pos_min = int(pos.min().item())
                        pos_max = int(pos.max().item())
                    else:
                        pos_min = -1
                        pos_max = -1

                    payload = torch.tensor([local_len, pos_min, pos_max], dtype=torch.long, device=device)
                    gathered = [torch.zeros_like(payload) for _ in range(dist.get_world_size(cp_pg))]
                    dist.all_gather(gathered, payload, group=cp_pg)

                    # Print once per CP group leader to avoid duplicate spam.
                    if dist.get_rank(cp_pg) == 0:
                        shard_stats = [
                            f"cp_rank{idx}:len={int(t[0].item())},pos=[{int(t[1].item())},{int(t[2].item())}]"
                            for idx, t in enumerate(gathered)
                        ]
                        print(f"[SHARD-DEBUG][{tag}] " + " | ".join(shard_stats))

                _log_cp_shards("post-context-pre-trunc", input_ids, position_ids)
                prefill_input_ids = input_ids
                prefill_position_ids = position_ids
                
                # Apply optimization during prefill
                if optimization == "baseline":
                    # No optimization - pure baseline
                    if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
                        print(f"[PREFILL-DEBUG] Running baseline - NO optimizations applied")
                    
                    with cm.kv_phase():
                        outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)
                        
                elif optimization == "quant":
                    if quant_transform is None:
                        raise ValueError("quant_transform required for quant optimization")
                    if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
                        print(f"[PREFILL-DEBUG] Quant-cp scaling_mode={quant_transform.scaling_mode}")
                    if rotate_method == "alltoall":
                        # Quant ring patch handles alltoall INT8 exchange; avoid double-quantizing.
                        with cm.kv_phase():
                            outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)
                    else:
                        with cm.kv_phase(), quant_mod.apply_transform(quant_transform):
                            outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)

                elif optimization in PRESS_MODES:
                    if press_transform is None:
                        raise ValueError("press_transform required for press optimization")
                    if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
                        print(
                            f"[PREFILL-DEBUG] method={optimization} compression_ratio={compression_ratio}"
                        )
                    with cm.kv_phase():
                        outputs = model(prefill_input_ids, position_ids=prefill_position_ids, use_cache=True)

                else:
                    raise ValueError(f"Unknown optimization: {optimization}")
    
    if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
        print(f"[PREFILL-DEBUG] Prefill phase completed")
        if outputs.past_key_values:
            kv_shape = outputs.past_key_values[0][0].shape
            print(f"[PREFILL-DEBUG] KV cache shape: {kv_shape}")
        print(f"[PREFILL-DEBUG] Logits shape: {outputs.logits.shape}")
    
    # Get communication metrics
    local_comm = cm.get_comm_tensor(device)
    bytes_tensor = local_comm[[0, 2]].clone()
    dist.all_reduce(bytes_tensor, op=dist.ReduceOp.SUM)
    kv_bytes_sum, comm_bytes_sum = bytes_tensor.tolist()
    
    if rank == 0 and os.environ.get("LONGBENCH_DEBUG", "0") == "1":
        print(f"[COMM-DEBUG] Prefill communication metrics:")
        print(f"[COMM-DEBUG]   KV bytes: {kv_bytes_sum/1e6:.2f} MB")
        print(f"[COMM-DEBUG]   Total comm bytes: {comm_bytes_sum/1e6:.2f} MB")
        print(f"[COMM-DEBUG]   Optimization: {optimization}")
        if optimization != "baseline":
            print(f"[COMM-DEBUG]   Expected reduction: {'Quantization: ~50%' if optimization == 'quant' else 'Eviction: ~30%' if optimization == 'evict' else 'Recomputation: Variable'}")
    
    # Cache rotation needs the full sequence length across CP ranks.
    if outputs.past_key_values:
        per_rank_seq_len = outputs.past_key_values[0][0].size(2)
        # Calculate total sequence length (per-rank * cp_size)
        cp_size = cp_mesh.mesh.shape[0] if cp_mesh.mesh.shape[0] > 1 else 1
        total_kv_seq_len = per_rank_seq_len * cp_size
    else:
        total_kv_seq_len = input_ids.size(1)
    
    expected_seq_len = input_ids.size(1)

    if optimization in PRESS_MODES and press_transform is not None:
        press_transform.suspend_for_decode()
    try:
        # Rotate KV cache from CP to TP for decode
        rotated_past = rotate_kv_cache_from_cp_to_tp(
            outputs.past_key_values,
            cp_mesh,
            tp_mesh,
            method=rotate_method,  # Use the actual rotation method (allgather or alltoall)
            seq_len=total_kv_seq_len  # Use TOTAL KV length (per-rank * cp_size) for proper concatenation
        )
    finally:
        if optimization in PRESS_MODES and press_transform is not None:
            press_transform.ensure_active()

    if optimization == "quant":
        if rank == 0:
            print("[QUANTIZATION] Disabled for TP decode phase (context manager already exited)")

    elif optimization in PRESS_MODES:
        if rank == 0:
            print("[PRESS] Disabled for TP decode (will re-enable before next prefill)")

    # Decode one token at a time using the rotated cache.
    with torch.no_grad():
        if rotated_past is None:
            if rank == 0:
                print(f"⚠️  WARNING: No KV cache found")
            rotated_past = outputs.past_key_values
        
        # Continue from the final prefill position, including padding offsets.
        last_prefill_position = position_ids[0, -1].item()
        start_position = last_prefill_position + 1
        
        if rank == 0:
            cache_seq_len = rotated_past[0][0].size(2)
            print(f"{optimization.upper()} mode - Manual TP decoding:")
            print(f"  Original sequence length: {original_seq_len} tokens")
            print(f"  Cache sequence length: {cache_seq_len} tokens")
            if cache_seq_len != original_seq_len:
                if optimization == "evict" and cache_seq_len < original_seq_len:
                    # Only show eviction percentage for actual eviction (cache < original)
                    eviction_pct = (1 - cache_seq_len / original_seq_len) * 100
                    print(f"  Evicted: {eviction_pct:.1f}% of tokens")
                elif cache_seq_len > original_seq_len:
                    # Cache is larger due to padding
                    padding_tokens = cache_seq_len - original_seq_len
                    print(f"  Note: +{padding_tokens} padding tokens for CP divisibility")
            # Show the actual starting position (automatically handles eviction + padding)
            print(f"  Last prefill position: {last_prefill_position}")
            print(f"  Starting decode position: {start_position}")
            print(f"  KV cache shape: K={rotated_past[0][0].shape}, V={rotated_past[0][1].shape}")
            print(f"  Generating {max_new_tokens} new tokens...")
        
        # Start with last input token
        next_token_id = input_ids[:, -1:].contiguous()
        generated_tokens_list = []
        current_past = rotated_past
        
        decode_debug_steps = int(os.environ.get("LONGBENCH_DECODE_DEBUG_STEPS", "3"))

        # Manual decoding loop
        for step in range(max_new_tokens):
            # Position for this decode step
            current_position = start_position + step
            position_ids_decode = torch.tensor([[current_position]], dtype=torch.long, device=device)
            
            # Forward pass for single token
            outputs_decode = model(
                input_ids=next_token_id,
                position_ids=position_ids_decode,
                past_key_values=current_past,
                use_cache=True,
            )
            
            # Get next token logits [batch=1, vocab_size]
            next_token_logits = outputs_decode.logits[:, -1, :]

            if temperature <= 0:
                next_token_id = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                # Sampling with temperature (official LongBench uses 0.1)
                next_token_logits = next_token_logits / temperature
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)

            if os.environ.get("LONGBENCH_DEBUG", "0") == "1" and rank == 0 and step < decode_debug_steps:
                debug_topk = torch.topk(next_token_logits, k=min(5, next_token_logits.size(-1)), dim=-1)
                ids = debug_topk.indices[0].tolist()
                vals = [float(v) for v in debug_topk.values[0]]
                print(f"[DECODE-DEBUG][step={step}] top_ids={ids} top_logits={[round(v,4) for v in vals]} chosen={next_token_id.item()}")
            
            # Check for EOS
            if next_token_id.item() == tokenizer.eos_token_id:
                break
            
            # Store generated token
            generated_tokens_list.append(next_token_id.item())
            
            # Update cache for next iteration
            current_past = outputs_decode.past_key_values
        
        # Decode generated tokens
        generated_text = tokenizer.decode(generated_tokens_list, skip_special_tokens=True)
    
    return generated_text, kv_bytes_sum / 1e6, comm_bytes_sum / 1e6  # Return text and comm loads in MB

# ========================= Main Evaluation Function =========================
def evaluate_optimization_strategy(
    model_name: str,
    optimization: str,
    cp_size: int,
    tp_size: int,
    keep_ratio: float = 0.7,
    compression_ratio: float = 0.5,
    num_sinks: int = 128,
    leverage_type: str = "kv_product",
    lagkv_n_sink: int = 64,
    lagkv_lag_size: int = 128,
    use_local_approximation: bool = True,
    use_random_leverage: bool = False,
    scaling_mode: str = "global",
    max_samples: Optional[int] = None,
    max_new_tokens: int = 128,
    temperature: float = 0.1,
    save_dir: str = "longbench_results",
    rotate_method: str = "allgather",
    eviction_scope: str = "pre_shard",
):
    """Evaluate a specific optimization strategy on LongBench v2."""
    
    select_optimization_modules(rotate_method)

    # Initialize distributed
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _init_log(
        "before cuda.set_device "
        f"LOCAL_RANK={os.environ.get('LOCAL_RANK')} "
        f"RANK={os.environ.get('RANK')} WORLD_SIZE={os.environ.get('WORLD_SIZE')} "
        f"MASTER_ADDR={os.environ.get('MASTER_ADDR')} MASTER_PORT={os.environ.get('MASTER_PORT')}"
    )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    _init_log(f"after cuda.set_device device={device}; before dist.init_process_group")

    dist_timeout_s = int(os.environ.get("LONGBENCH_DIST_TIMEOUT", "120"))
    dist.init_process_group("nccl", timeout=timedelta(seconds=dist_timeout_s))
    _init_log("after dist.init_process_group")
    rank = dist.get_rank()
    world = dist.get_world_size()
    
    assert world == cp_size * tp_size, f"World size ({world}) must equal cp_size * tp_size ({cp_size * tp_size})"
    
    set_rotate_method(rotate_method)

    if os.environ.get("LONGBENCH_GQA_POSTCOMM", "0") == "1":
        sys.path.insert(0, str(Path(__file__).parent))
        from longbench_gqa_patch import apply_gqa_postcomm_patch
        import torch.distributed.tensor.experimental as _dt_exp
        apply_gqa_postcomm_patch()
        globals()["context_parallel"] = _dt_exp.context_parallel
        if rank == 0:
            print("[LONGBENCH] LONGBENCH_GQA_POSTCOMM=1: GQA post-comm patch active (KV stays reduced during ring comm)")

    quant_alltoall_impl = None
    if rotate_method == "alltoall" and optimization == "quant":
        try:
            from cope.methods import quantcp

            quantcp.patch_alltoall_packed_quant()
            quant_alltoall_impl = "quantcp"
            if rank == 0:
                print("[QUANT-ALLTOALL] Enabled quantcp packed alltoall quantization (scaling_mode=local)")
        except Exception as exc:
            if rank == 0:
                print(f"[QUANT-ALLTOALL][WARN] Failed to patch alltoall quant: {exc}")
    quant_alltoall_patched = rotate_method == "alltoall" and optimization == "quant"
    
    if rank == 0:
        print(f"="*80)
        print(f"LongBench v2 Evaluation: {optimization.upper()}")
        print(f"="*80)
        print(f"Model: {model_name}")
        print(f"Optimization: {optimization}")
        print(f"CP Size: {cp_size}, TP Size: {tp_size}")
        print(f"Keep Ratio: {keep_ratio}")
        print(f"Scaling Mode: {scaling_mode}")
        print(f"Eviction Scope: {eviction_scope}")
        print(f"Max samples: {max_samples or 'all'}")
        print(f"="*80)
    
    # Load model configuration
    model_map, maxlen_map = load_model_config()
    
    # Load model
    if rank == 0:
        print("Loading model...")
    
    # Handle model path mapping (same as official LongBench)
    if model_map and model_name in model_map:
        model_path = model_map[model_name]
        if rank == 0:
            print(f"Model mapping: {model_name} -> {model_path}")
    else:
        # Fallback: use model_name directly if config not found
        model_path = model_name
        if rank == 0:
            print(f"Warning: Using model_name directly as path: {model_path}")
    
    # Use the model-specific context limit when available.
    if maxlen_map and model_name in maxlen_map:
        model_max_length = maxlen_map[model_name]
        if rank == 0:
            print(f"Max length from config: {model_max_length}")
    else:
        # Fallback: use default max length
        model_max_length = 120000  # LongBench v2 default
        if rank == 0:
            print(f"Warning: Model not in config, using default: {model_max_length}")

    # Cap context length for known OOM-prone configs
    _OOM_PRONE_MODEL_SUBSTRINGS = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
    if any(s in model_name for s in _OOM_PRONE_MODEL_SUBSTRINGS) and model_max_length > 65536:
        if rank == 0:
            print(f"Warning: Capping max length to 65536 for {model_name} to avoid OOM")
        model_max_length = 65536
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=None
    )
    
    if rank == 0:
        model_actual_max = getattr(model.config, 'max_position_embeddings', None)
        if model_actual_max:
            print(f"Model's max_position_embeddings: {model_actual_max}")
            if model_max_length > model_actual_max:
                print(f"Note: Using {model_max_length} > {model_actual_max} (model may use RoPE scaling)")
        print(f"Using max length: {model_max_length}")
    
    # Move model to device and set to eval mode
    model = model.to(device).eval()
    
    baseline_debug_hooks = None
    baseline_rotater_logging = False

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    
    # Use resolved model max length for truncation
    max_length = model_max_length

    # Setup 2D mesh (CP + TP)
    mesh = init_device_mesh("cuda", (cp_size, tp_size), mesh_dim_names=("cp", "tp"))
    cp_mesh = mesh["cp"]
    tp_mesh = mesh["tp"]
    _cp_options.enable_load_balance = True
    
    # Apply TP sharding if tp_size > 1
    if _TP_PARALLEL_AVAILABLE and tp_size > 1:
        if rank == 0:
            print("Applying tensor parallelism...")
        
        # Check TP constraints
        cfg = model.config
        num_heads = cfg.num_attention_heads
        hidden_size = cfg.hidden_size
        assert num_heads % tp_size == 0, f"num_heads ({num_heads}) must be divisible by tp_size ({tp_size})"
        assert hidden_size % tp_size == 0, f"hidden_size ({hidden_size}) must be divisible by tp_size ({tp_size})"
        
        model = apply_model_tp(model, tp_mesh)
        dist.barrier()
        model.eval()
        
        if rank == 0:
            print(f"✓ TP sharding applied (tp_size={tp_size})")
    
    # Setup optimization
    quant_transform = None
    recomp_transform = None
    hybrid_transform = None
    hybrid_plan = None
    press_transform = None
    
    if optimization == "quant":
        if scaling_mode == "local":
            if rank == 0:
                print("[SETUP] Using standalone quantization (quantcp, packed local scale)")
            from cope.methods import quantcp

            quant_transform = quantcp.make_packed_allgather_transform()
        else:
            raise ValueError(
                f"Unsupported scaling mode {scaling_mode!r}. Use --scaling_mode local."
            )

        if rank == 0:
            print(f"✓ Quantization ready (standalone, scaling_mode={scaling_mode})")

    elif optimization == "lagkv_press":
        if rank == 0:
            print("[SETUP] Using LagKVPress CP ring pruning")
        press_transform = evictcp.make_lagkv_press_transform(
            compression_ratio=compression_ratio,
            preserve_load_balance_chunks=_cp_options.enable_load_balance,
            n_sink=lagkv_n_sink,
            lag_size=lagkv_lag_size,
        )
        press_transform.setup()
        if rank == 0:
            print(
                "✓ LagKVPress ready "
                f"(compression_ratio={compression_ratio}, "
                f"n_sink={lagkv_n_sink}, lag_size={lagkv_lag_size})"
            )
    elif optimization == "lagkv_int8_hybrid":
        from cope.methods.evictcp_quantcp_hybrid import make_lagkv_int8_hybrid
        if rank == 0:
            print("[SETUP] Using LagKV+INT8 hybrid CP ring pruning")
        press_transform = make_lagkv_int8_hybrid(
            compression_ratio=compression_ratio,
            preserve_lb_chunks=_cp_options.enable_load_balance,
            quant_scaling=scaling_mode,
            n_sink=lagkv_n_sink,
            lag_size=lagkv_lag_size,
        )
        press_transform.setup()
        if rank == 0:
            print(
                "✓ lagkv_int8_hybrid ready "
                f"(compression_ratio={compression_ratio}, "
                f"n_sink={lagkv_n_sink}, lag_size={lagkv_lag_size}, "
                f"scaling={scaling_mode})"
            )
    elif optimization == "merge_kv_allgpu":
        from cope.methods import mergecp as merge_kv_allgpu_mod
        if rank == 0:
            print("[SETUP] Using on-device (all-GPU) cosine-similarity KV merge (ring communication)")
        lag_size = lagkv_lag_size if lagkv_lag_size else 128
        press_transform = merge_kv_allgpu_mod.make_kv_merge_allgpu_transform(
            compression_ratio=compression_ratio,
            n_sink=lagkv_n_sink,
            lag_size=lag_size,
            preserve_load_balance_chunks=_cp_options.enable_load_balance,
        )
        press_transform.setup()
        if rank == 0:
            print(
                f"✓ merge_kv_allgpu ready "
                f"(compression_ratio={compression_ratio}, "
                f"n_sink={lagkv_n_sink}, lag_size={lag_size})"
            )
    elif optimization == "merge_quant_allgpu_hybrid":
        from cope.methods.mergecp_quantcp_hybrid import make_merge_quant_allgpu_hybrid
        if rank == 0:
            print("[SETUP] Using MergeKV(all-GPU) + packed-INT8-quant hybrid CP ring compression")
        lag_size = lagkv_lag_size if lagkv_lag_size else 128
        press_transform = make_merge_quant_allgpu_hybrid(
            compression_ratio=compression_ratio,
            n_sink=lagkv_n_sink,
            lag_size=lag_size,
            preserve_lb_chunks=_cp_options.enable_load_balance,
        )
        press_transform.setup()
        if rank == 0:
            print(
                f"✓ merge_quant_allgpu_hybrid ready "
                f"(compression_ratio={compression_ratio}, "
                f"n_sink={lagkv_n_sink}, lag_size={lag_size})"
            )

    if rank == 0:
        print("Loading LongBench v2 dataset...")
        
        try:
            from datasets import load_dataset
            dataset = load_dataset('THUDM/LongBench-v2', split='train')
            data = [{
                "_id": item["_id"], 
                "domain": item["domain"], 
                "sub_domain": item["sub_domain"], 
                "difficulty": item["difficulty"], 
                "length": item["length"], 
                "question": item["question"], 
                "choice_A": item["choice_A"], 
                "choice_B": item["choice_B"], 
                "choice_C": item["choice_C"], 
                "choice_D": item["choice_D"], 
                "answer": item["answer"], 
                "context": item["context"]
            } for item in dataset]
        except Exception as e:
            print(f"Failed to load from HuggingFace: {e}")
            print("Falling back to local data.json...")
            
            local_json = 'data.json'
            if os.path.exists(local_json):
                with open(local_json, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            else:
                # Download from HuggingFace
                import urllib.request
                url = "https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/main/data.json"
                print(f"  Downloading from {url}...")
                urllib.request.urlretrieve(url, local_json)
                with open(local_json, 'r', encoding='utf-8') as f:
                    data = json.load(f)
        
        if max_samples:
            data = data[:max_samples]
        
        print(f"✓ Loaded {len(data)} samples")
    else:
        data = None
    
    # Broadcast data to all ranks
    import pickle
    if rank == 0:
        data_bytes = pickle.dumps(data)
        data_size = torch.tensor([len(data_bytes)], dtype=torch.long, device=device)
    else:
        data_size = torch.tensor([0], dtype=torch.long, device=device)
    
    dist.broadcast(data_size, src=0)
    
    if rank == 0:
        data_tensor = torch.ByteTensor(list(data_bytes)).to(device)
    else:
        data_tensor = torch.ByteTensor([0] * data_size.item()).to(device)
    
    dist.broadcast(data_tensor, src=0)
    
    if rank != 0:
        data = pickle.loads(bytes(data_tensor.cpu().numpy()))
    
    # Load prompt template (try multiple paths)
    template_paths = [
        'prompts/0shot.txt',  # Current directory
        'LongBench/prompts/0shot.txt',  # From parent directory
        os.path.join(os.path.dirname(__file__), 'prompts/0shot.txt'),  # Relative to script
    ]
    
    template = None
    for template_path in template_paths:
        if os.path.exists(template_path):
            template = open(template_path, encoding='utf-8').read()
            if rank == 0:
                print(f"Using prompt template: {template_path}")
            break
    
    if template is None:
        raise FileNotFoundError("prompts/0shot.txt not found in any expected location")
    
    # Prepare output
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
    
    # Generate output filename with only relevant parameters
    model_slug = model_name.replace('/', '_')
    if optimization == 'evict':
        out_file = os.path.join(save_dir, f"{model_slug}_{optimization}_kr{keep_ratio}.jsonl")
    elif optimization == 'quant':
        out_file = os.path.join(save_dir, f"{model_slug}_{optimization}_sm{scaling_mode}.jsonl")
    elif optimization in HYBRID_MODES:
        suffix = []
        if "evict" in optimization:
            suffix.append(f"kr{keep_ratio}")
        if "quant" in optimization or optimization == "all-three":
            suffix.append(f"sm{scaling_mode}")
        suffix_str = "_" + "_".join(suffix) if suffix else ""
        out_file = os.path.join(save_dir, f"{model_slug}_{optimization}{suffix_str}.jsonl")
    elif optimization in PRESS_MODES:
        out_file = os.path.join(save_dir, f"{model_slug}_{optimization}_cr{compression_ratio}.jsonl")
    else:
        out_file = os.path.join(save_dir, f"{model_slug}_{optimization}.jsonl")

    # Check for existing results to resume
    completed_ids = set()
    if rank == 0 and os.path.exists(out_file):
        print(f"Found existing results file: {out_file}")
        with open(out_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    result = json.loads(line.strip())
                    completed_ids.add(result['_id'])
                except:
                    continue
        print(f"Found {len(completed_ids)} completed samples, resuming from where we left off...")
    
    # Broadcast completed IDs to all ranks
    if rank == 0:
        completed_ids_bytes = pickle.dumps(completed_ids)
        completed_ids_size = torch.tensor([len(completed_ids_bytes)], dtype=torch.long, device=device)
    else:
        completed_ids_size = torch.tensor([0], dtype=torch.long, device=device)
    
    dist.broadcast(completed_ids_size, src=0)
    
    if rank == 0:
        completed_ids_tensor = torch.ByteTensor(list(completed_ids_bytes)).to(device)
    else:
        completed_ids_tensor = torch.ByteTensor([0] * completed_ids_size.item()).to(device)
    
    dist.broadcast(completed_ids_tensor, src=0)
    
    if rank != 0:
        completed_ids = pickle.loads(bytes(completed_ids_tensor.cpu().numpy()))
    
    # Filter out completed samples
    remaining_data = [item for item in data if item['_id'] not in completed_ids]
    
    # Sort samples by subdomain for taskwise evaluation
    # This ensures all samples from one task type are processed together
    remaining_data = sorted(remaining_data, key=lambda x: (x.get('sub_domain', 'Unknown'), x.get('_id', '')))
    
    if rank == 0:
        print(f"Evaluating {len(remaining_data)} remaining samples (out of {len(data)} total)...")
        print(f"Samples sorted by subdomain for taskwise evaluation")
        print(f"Output: {out_file}")
        print()

    # Evaluate
    results = []
    total_kv_load = 0.0
    total_comm_load = 0.0
    total_time = 0.0
    
    # Track current subdomain for progress reporting
    current_subdomain = None
    subdomain_sample_count = 0
    
    if rank == 0:
        pbar = tqdm(remaining_data, desc=f"Evaluating {optimization}")
    else:
        pbar = remaining_data
    
    for item in pbar:
        try:
            # Print progress when starting a new subdomain
            subdomain = item.get('sub_domain', 'Unknown')
            if subdomain != current_subdomain:
                if rank == 0:
                    if current_subdomain is not None:
                        print(f"✓ Completed {subdomain_sample_count} samples from '{current_subdomain}'")
                    print(f"\n{'='*80}")
                    print(f"Starting task: {subdomain}")
                    print(f"{'='*80}\n")
                current_subdomain = subdomain
                subdomain_sample_count = 0
            subdomain_sample_count += 1
            
            # Build prompt
            prompt = build_prompt(item, template)
            
            # Run inference
            start_time = time.time()
            generated_text, kv_load_mb, comm_load_mb = run_inference_with_optimization(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                cp_mesh=cp_mesh,
                tp_mesh=tp_mesh,
                device=device,
                optimization=optimization,
                rank=rank,
                keep_ratio=keep_ratio,
                quant_transform=quant_transform,
                hybrid_transform=hybrid_transform,
                recomp_transform=recomp_transform,
                press_transform=press_transform,
                compression_ratio=compression_ratio,
                num_sinks=num_sinks,
                leverage_type=leverage_type,
                lagkv_n_sink=lagkv_n_sink,
                lagkv_lag_size=lagkv_lag_size,
                use_local_approximation=use_local_approximation,
                use_random_leverage=use_random_leverage,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                rotate_method=rotate_method,
                eviction_scope=eviction_scope,
            )
            elapsed_time = time.time() - start_time
            
            # Extract answer
            pred = extract_answer(generated_text)
            correct = (pred == item['answer']) if pred else False
            
            # Store result
            result = {
                '_id': item['_id'],
                'domain': item['domain'],
                'sub_domain': item['sub_domain'],
                'difficulty': item['difficulty'],
                'length': item['length'],
                'question': item['question'],
                'answer': item['answer'],
                'pred': pred,
                'judge': correct,
                'response': generated_text[:500],  # Truncate for storage
                'kv_load_mb': kv_load_mb,
                'comm_load_mb': comm_load_mb,
                'time_ms': elapsed_time * 1000,
                'optimization': optimization,
            }
            
            # Add optimization-specific parameters
            if optimization == 'evict':
                result['keep_ratio'] = keep_ratio
            if optimization == 'quant':
                result['scaling_mode'] = scaling_mode
            
            results.append(result)
            total_kv_load += kv_load_mb
            total_comm_load += comm_load_mb
            total_time += elapsed_time
            
            # Save incrementally (only rank 0)
            if rank == 0:
                with open(out_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
        
        except Exception as e:
            if rank == 0:
                print(f"\n❌ Error on {item['_id']}: {e}")
                import traceback
                traceback.print_exc()
                
                # Log failed sample for debugging
                failed_result = {
                    '_id': item['_id'],
                    'domain': item['domain'],
                    'sub_domain': item['sub_domain'],
                    'error': str(e),
                    'optimization': optimization,
                }
                
                # Add optimization-specific parameters
                if optimization == 'evict':
                    failed_result['keep_ratio'] = keep_ratio
                if optimization == 'quant':
                    failed_result['scaling_mode'] = scaling_mode
                
                # Save failed sample with parameter-specific filename
                if optimization == 'evict':
                    failed_file = os.path.join(save_dir, f"{model_slug}_{optimization}_kr{keep_ratio}_failed.jsonl")
                elif optimization == 'quant':
                    failed_file = os.path.join(save_dir, f"{model_slug}_{optimization}_sm{scaling_mode}_failed.jsonl")
                elif optimization in HYBRID_MODES:
                    suffix = []
                    if "evict" in optimization:
                        suffix.append(f"kr{keep_ratio}")
                    if "quant" in optimization or optimization == "all-three":
                        suffix.append(f"sm{scaling_mode}")
                    suffix_str = "_" + "_".join(suffix) if suffix else ""
                    failed_file = os.path.join(save_dir, f"{model_slug}_{optimization}{suffix_str}_failed.jsonl")
                elif optimization in PRESS_MODES:
                    failed_file = os.path.join(save_dir, f"{model_slug}_{optimization}_cr{compression_ratio}_failed.jsonl")
                else:
                    failed_file = os.path.join(save_dir, f"{model_slug}_{optimization}_failed.jsonl")
                with open(failed_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(failed_result, ensure_ascii=False) + '\n')
            # NCCL communicator abort is permanent — re-raise so torchrun exits
            # and the outer bash retry loop restarts with a fresh communicator.
            if "NCCL communicator was aborted" in str(e):
                raise
            continue
    
    # Print completion message for the last subdomain
    if rank == 0 and current_subdomain is not None:
        print(f"\n✓ Completed {subdomain_sample_count} samples from '{current_subdomain}'")
    
    # Summary - Calculate totals from ALL samples in the result file (including resumed samples)
    if rank == 0 and results:
        # Load all results from the file to get complete statistics
        all_results = []
        if os.path.exists(out_file):
            with open(out_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        result = json.loads(line.strip())
                        all_results.append(result)
                    except:
                        continue
        
        # Calculate statistics from ALL samples
        total_samples = len(all_results)
        total_correct = sum(1 for r in all_results if r.get('judge', False))
        total_accuracy = total_correct / total_samples * 100 if total_samples > 0 else 0
        
        # Calculate averages from ALL samples
        total_kv_all = sum(r.get('kv_load_mb', 0) for r in all_results)
        total_comm_all = sum(r.get('comm_load_mb', 0) for r in all_results)
        total_time_all = sum(r.get('time_ms', 0) for r in all_results) / 1000  # Convert ms to seconds
        
        avg_kv_load_all = total_kv_all / total_samples if total_samples > 0 else 0
        avg_comm_load_all = total_comm_all / total_samples if total_samples > 0 else 0
        avg_time_all = total_time_all / total_samples if total_samples > 0 else 0
        
        # Current run statistics (for comparison)
        current_correct = sum(1 for r in results if r['judge'])
        current_accuracy = current_correct / len(results) * 100 if len(results) > 0 else 0
        
        print(f"\n{'='*80}")
        print(f"EVALUATION SUMMARY: {optimization.upper()}")
        print(f"{'='*80}")
        print(f"Model: {model_name}")
        print(f"Optimization: {optimization}")
        print(f"Keep Ratio: {keep_ratio}")
        print(f"Eviction Scope: {eviction_scope}")
        print(f"Scaling Mode: {scaling_mode}")
        print(f"Total Samples: {total_samples} (Current run: {len(results)})")
        print(f"Total Accuracy: {total_accuracy:.2f}% ({total_correct}/{total_samples})")
        print(f"Current Run Accuracy: {current_accuracy:.2f}% ({current_correct}/{len(results)})")
        print(f"Avg KV Load: {avg_kv_load_all:.2f} MB")
        print(f"Avg Comm Load: {avg_comm_load_all:.2f} MB")
        print(f"Avg Time: {avg_time_all:.2f} s")
        print(f"{'='*80}")
        
        # Save summary with TOTAL statistics
        summary = {
            'model': model_name,
            'optimization': optimization,
            'samples': total_samples,  # Total samples across all runs
            'accuracy': total_accuracy,  # Total accuracy across all runs
            'correct': total_correct,  # Total correct across all runs
            'total': total_samples,
            'avg_kv_load_mb': avg_kv_load_all,
            'avg_comm_load_mb': avg_comm_load_all,
            'avg_time_s': avg_time_all,
            'current_run_samples': len(results),  # Samples processed in this run
            'current_run_accuracy': current_accuracy,  # Accuracy of current run only
        }
        
        if optimization == 'quant':
            summary['scaling_mode'] = scaling_mode
        if optimization in HYBRID_MODES:
            summary['keep_ratio'] = keep_ratio
            summary['scaling_mode'] = scaling_mode
            if "evict" in optimization:
                summary['eviction_scope'] = eviction_scope
        
        # Generate filename with only relevant parameters
        model_slug = model_name.replace('/', '_')
        if optimization == 'evict':
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}_kr{keep_ratio}_summary.json")
        elif optimization == 'quant':
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}_sm{scaling_mode}_summary.json")
        elif optimization in HYBRID_MODES:
            suffix = []
            if "evict" in optimization:
                suffix.append(f"kr{keep_ratio}")
            if "quant" in optimization or optimization == "all-three":
                suffix.append(f"sm{scaling_mode}")
            suffix_str = "_" + "_".join(suffix) if suffix else ""
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}{suffix_str}_summary.json")
        elif optimization in PRESS_MODES:
            summary['compression_ratio'] = compression_ratio
            if optimization in {"cur_press", "cur_press_key", "cur_press_value"}:
                summary['num_sinks'] = num_sinks
                summary['leverage_type'] = leverage_type
                summary['use_local_approximation'] = use_local_approximation
                summary['use_random_leverage'] = use_random_leverage
            if optimization in {"lagkv_press", "lagkv_int8_hybrid"}:
                summary['lagkv_n_sink'] = lagkv_n_sink
                summary['lagkv_lag_size'] = lagkv_lag_size
            if optimization == "lagkv_int8_hybrid":
                summary['scaling_mode'] = scaling_mode

        if optimization == 'evict':
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}_kr{keep_ratio}_summary.json")
        elif optimization == 'quant':
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}_sm{scaling_mode}_summary.json")
        elif optimization in HYBRID_MODES:
            suffix = []
            if "evict" in optimization:
                suffix.append(f"kr{keep_ratio}")
            if "quant" in optimization or optimization == "all-three":
                suffix.append(f"sm{scaling_mode}")
            suffix_str = "_" + "_".join(suffix) if suffix else ""
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}{suffix_str}_summary.json")
        elif optimization in PRESS_MODES:
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}_cr{compression_ratio}_summary.json")
        else:
            summary_file = os.path.join(save_dir, f"{model_slug}_{optimization}_summary.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"Summary saved to: {summary_file}")

    try:
        if press_transform is not None:
            press_transform.cleanup()
            if rank == 0:
                print("[CLEANUP] Cleaned up press optimization")
    except Exception as e:
        if rank == 0:
            print(f"[CLEANUP] Warning: Failed to cleanup press optimization: {e}")

    if quant_alltoall_patched:
        try:
            if quant_alltoall_impl == "quantcp":
                from cope.methods import quantcp

                quantcp.unpatch_alltoall_packed_quant()
                if rank == 0:
                    print("[CLEANUP] Unpatched quantcp packed alltoall quantization")
        except Exception as e:
            if rank == 0:
                print(f"[CLEANUP] Warning: Failed to unpatch alltoall quant: {e}")

    try:
        dist.destroy_process_group()
    except Exception as e:
        if rank == 0:
            print(f"[CLEANUP] Warning: Failed to destroy process group: {e}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "-m", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--optimization", "-opt", type=str, required=True,
                       choices=["baseline", "quant",
                                "lagkv_press", "lagkv_int8_hybrid",
                                "merge_kv_allgpu", "merge_quant_allgpu_hybrid"],
                       help="Optimization method to evaluate")
    parser.add_argument("--cp_size", type=int, default=4,
                       help="Context parallelism size")
    parser.add_argument("--tp_size", type=int, default=2,
                       help="Tensor parallelism size")
    parser.add_argument("--keep_ratio", type=float, default=0.7,
                       help="Keep ratio for eviction (0.7 = keep 70%, evict 30%)")
    parser.add_argument("--scaling_mode", type=str, default="local",
                       choices=["global", "local"],
                       help="Quantization scaling mode")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to evaluate (for testing)")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                       help="Maximum new tokens to generate per sample")
    parser.add_argument("--temperature", type=float, default=0.1,
                       help="Sampling temperature (official LongBench uses 0.1)")
    parser.add_argument("--save_dir", "-s", type=str, default="longbench_results")
    parser.add_argument("--rotate_method", type=str, default="allgather",
                       choices=["allgather", "alltoall"],
                       help="CP KV rotation method for prefill")
    parser.add_argument(
        "--eviction_scope",
        type=str,
        default="pre_shard",
        choices=["pre_shard", "shard"],
        help="Eviction application scope: pre-shard (legacy) or shard (post-sharding per CP rank)",
    )
    parser.add_argument("--compression_ratio", type=float, default=0.5,
                       help="Compression ratio for press methods (fraction of tokens to prune)")
    parser.add_argument("--num_sinks", type=int, default=128,
                       help="Number of sink tokens for CURPress")
    parser.add_argument("--leverage_type", type=str, default="kv_product",
                       choices=["key", "value", "kv_avg", "kv_product"],
                       help="Leverage type for CURPress")
    parser.add_argument("--lagkv_n_sink", type=int, default=16,
                       help="Protected prefix token count for LagKVPress")
    parser.add_argument("--lagkv_lag_size", type=int, default=128,
                       help="Partition size for LagKVPress")
    parser.add_argument("--no_local_approx", action="store_true",
                       help="Disable local approximation for CURPress")
    parser.add_argument("--use_random_leverage", action="store_true",
                       help="Use random leverage for CURPress")

    args = parser.parse_args()

    evaluate_optimization_strategy(
        model_name=args.model,
        optimization=args.optimization,
        cp_size=args.cp_size,
        tp_size=args.tp_size,
        keep_ratio=args.keep_ratio,
        compression_ratio=args.compression_ratio,
        num_sinks=args.num_sinks,
        leverage_type=args.leverage_type,
        lagkv_n_sink=args.lagkv_n_sink,
        lagkv_lag_size=args.lagkv_lag_size,
        use_local_approximation=not args.no_local_approx,
        use_random_leverage=args.use_random_leverage,
        scaling_mode=args.scaling_mode,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        save_dir=args.save_dir,
        rotate_method=args.rotate_method,
        eviction_scope=args.eviction_scope,
    )

if __name__ == "__main__": 
    main()
