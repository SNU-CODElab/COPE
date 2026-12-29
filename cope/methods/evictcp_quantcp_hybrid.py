"""Evict-cp+Q quantizes the KV tokens selected by Evict-cp for communication.

Data flow per ring step (i>0, receiving from a remote rank):

  1. press : score KV → keep n_keep tokens  [B, H_kv, n_keep, D]
  2. quant : encode K, V → flat uint8 buffer [total_bytes]
  3. ring  : send uint8 buffer, receive uint8 buffer from neighbor
  4. dequant: decode uint8 buffer → float K, V  [B, H_kv, n_keep, D]
  5. attend: SDPA with the remote KV (is_causal=False for remote steps)

At i=0 (local step), the full uncompressed float KV is used for correct
causal attention — only the *communication* payload is compressed.

Supported press scorer: LagKV.
Supported quant modes   : int8-global, int8-local, int4-local, int2-local

Flat buffer layout (all bytes stored as uint8):

  INT8 global  : [q_k | q_v]
  INT8 local   : [q_k | q_v | scale_k_f32 | scale_v_f32]
  INT4/INT2    : [packed_k | packed_v | scale_k_f32 | zero_k_f32
                                      | scale_v_f32 | zero_v_f32]

All sizes are fully determined by press config + input shapes, so every rank
can independently compute the expected receive-buffer size — no side-channel
communication is needed.

Usage example::

    t = make_lagkv_int8_hybrid(compression_ratio=0.5, quant_scaling="local")
    t.setup()
    with apply_transform(t):
        outputs = model(input_ids, ...)
    t.cleanup()
"""

import os
import math
from typing import Callable, Literal

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc_ops

from cope.utils.comm_transform import CommTransform
from cope.methods.evictcp import (
    _lagkv_scores,
    _maybe_expand_kv_heads,
    _resolve_process_group,
    select_kv_by_scoring,
)
from cope.methods.quantcp import _quantize_local, _dequantize, _pack, _unpack, _padded_size

# ---------------------------------------------------------------------------
# Quantisation primitives
# ---------------------------------------------------------------------------

def _pack_int4(x: torch.Tensor) -> torch.Tensor:
    """Pack values in [0, 15] (uint8) into half-size uint8 (2 nibbles per byte)."""
    t = x.to(torch.uint8)
    assert t.shape[-1] % 2 == 0, f"INT4 pack requires even last dim, got {t.shape[-1]}"
    return ((t[..., 0::2] << 4) | (t[..., 1::2] & 0x0F)).contiguous()


def _unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    shape = list(packed.shape)
    shape[-1] *= 2
    out = torch.empty(shape, dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = (packed >> 4) & 0x0F
    out[..., 1::2] = packed & 0x0F
    return out


def _pack_int2(x: torch.Tensor) -> torch.Tensor:
    """Pack values in [0, 3] (uint8) into quarter-size uint8 (4 crumbs per byte)."""
    t = x.to(torch.uint8)
    assert t.shape[-1] % 4 == 0, f"INT2 pack requires last dim % 4 == 0, got {t.shape[-1]}"
    return (
        ((t[..., 0::4] & 0x03) << 6)
        | ((t[..., 1::4] & 0x03) << 4)
        | ((t[..., 2::4] & 0x03) << 2)
        | (t[..., 3::4] & 0x03)
    ).contiguous()


def _unpack_int2(packed: torch.Tensor) -> torch.Tensor:
    shape = list(packed.shape)
    shape[-1] *= 4
    out = torch.empty(shape, dtype=torch.uint8, device=packed.device)
    out[..., 0::4] = (packed >> 6) & 0x03
    out[..., 1::4] = (packed >> 4) & 0x03
    out[..., 2::4] = (packed >> 2) & 0x03
    out[..., 3::4] = packed & 0x03
    return out


def _pad_to_mult(x: torch.Tensor, m: int) -> tuple[torch.Tensor, int]:
    """Pad the last dim to a multiple of m. Returns (padded, original_last)."""
    last = x.shape[-1]
    if last % m == 0:
        return x, last
    return torch.nn.functional.pad(x, (0, m - last % m)), last


def _quant_asymmetric(
    x: torch.Tensor, bit_width: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric min-max quantisation. Returns (q_uint8, scale_f32, zero_f32)."""
    max_val = (1 << bit_width) - 1
    xf = x.float()
    orig_shape = xf.shape
    last = orig_shape[-1]

    if group_size > 0 and last >= group_size:
        if last % group_size != 0:
            pad = group_size - last % group_size
            xf = torch.nn.functional.pad(xf, (0, pad))
        new_last = xf.shape[-1]
        n_groups = new_last // group_size
        g = xf.reshape(*orig_shape[:-1], n_groups, group_size)
        g_min = g.min(dim=-1, keepdim=True).values
        g_max = g.max(dim=-1, keepdim=True).values
        scale = (g_max - g_min).clamp_min(1e-12) / max_val
        zero = g_min
        q = torch.clamp(torch.round((g - zero) / scale), 0, max_val).to(torch.uint8)
        # Flatten back, trim padding
        q_flat = q.reshape(*orig_shape[:-1], new_last)[..., :last]
        return q_flat, scale.squeeze(-1).float(), zero.squeeze(-1).float()
    else:
        x_min, x_max = xf.min(), xf.max()
        scale = ((x_max - x_min) / max_val + 1e-12).unsqueeze(0)
        zero = x_min.unsqueeze(0)
        q = torch.clamp(torch.round((xf - zero) / scale), 0, max_val).to(torch.uint8)
        return q, scale.float(), zero.float()


def _dequant_asymmetric(
    q: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    out_dtype: torch.dtype,
    group_size: int,
    orig_last: int,
) -> torch.Tensor:
    """Dequantise asymmetric uint8 → float."""
    qf = q.float()

    if group_size > 0 and scale.dim() >= 1 and scale.shape[-1] > 1:
        orig_shape = qf.shape
        n_groups = scale.shape[-1]
        last = orig_shape[-1]
        if last % group_size != 0:
            pad = group_size - last % group_size
            qf = torch.nn.functional.pad(qf, (0, pad))
        g = qf.reshape(*orig_shape[:-1], n_groups, group_size)
        out = (g * scale.unsqueeze(-1) + zero.unsqueeze(-1))
        out = out.reshape(*orig_shape[:-1], -1)[..., :orig_last]
        return out.to(out_dtype)
    else:
        return (qf * scale + zero).to(out_dtype)


# ---------------------------------------------------------------------------
# Flat-buffer encode / decode
# ---------------------------------------------------------------------------
# Buffer layout (all stored as contiguous uint8):
#
#   INT8 global  : [q_k_bytes (N)          | q_v_bytes (N)]
#   INT8 local   : [q_k_bytes (N)          | q_v_bytes (N)
#                   | sk_f32_bytes (4)      | sv_f32_bytes (4)]
#   INT4/INT2    : [packed_k_bytes (N/f)    | packed_v_bytes (N/f)
#                   | sk_f32_bytes (G*4)    | zk_f32_bytes (G*4)
#                   | sv_f32_bytes (G*4)    | zv_f32_bytes (G*4)]
#
# where N = numel(k), f = pack_factor (2 for INT4, 4 for INT2),
#       G = numel(scale_k) (floats).
#
# All sizes are deterministic from (k_shape, quant config) — every rank knows
# exactly how large the receive buffer will be.

class _BufMeta:
    """Layout descriptor for one flat uint8 encode/decode round."""

    __slots__ = (
        "pk", "pv",        # number of uint8 elements for packed_k / packed_v
        "sk", "sv",        # number of float32 elements for scale tensors (0 = global)
        "has_zero",        # True for INT4/INT2 (carry zero_point alongside scale)
        "k_shape", "v_shape",
        "total",           # total uint8 elements in the flat buffer
        "kivi_mode",       # True = K was transposed [N,D]→[D,N] before quantization
        "packed_local",    # True = INT8 local mode, quantcp packed-scale layout
    )

    def __init__(self, pk, pv, sk, sv, has_zero, k_shape, v_shape, kivi_mode=False, packed_local=False):
        self.pk = pk
        self.pv = pv
        self.sk = sk
        self.sv = sv
        self.has_zero = has_zero
        self.k_shape = k_shape
        self.v_shape = v_shape
        self.kivi_mode = kivi_mode
        self.packed_local = packed_local
        if packed_local:
            # quantcp packed layout: [int8 data (pk+pv) | f32 scale (4B) | align pad]
            self.total = _padded_size(pk + pv)
        else:
            # float32 metadata: each float takes 4 uint8 bytes
            meta_floats = sk + sv
            if has_zero:
                meta_floats *= 2   # also zero_k and zero_v
            self.total = pk + pv + meta_floats * 4


def _encode_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    bit_width: int,
    scaling: str,
    group_size: int,
    global_scale_k: float = None,
    global_scale_v: float = None,
) -> tuple[torch.Tensor, "_BufMeta"]:
    """Encode K+V into a flat uint8 buffer with embedded quant metadata."""
    k_shape = tuple(k.shape)
    v_shape = tuple(v.shape)

    if bit_width == 8:
        if scaling == "global":
            assert global_scale_k is not None and global_scale_v is not None
            q_k = torch.clamp(torch.round(k.float() / global_scale_k), -127, 127).to(torch.int8)
            q_v = torch.clamp(torch.round(v.float() / global_scale_v), -127, 127).to(torch.int8)
            pk = q_k.contiguous().view(torch.uint8).reshape(-1)
            pv = q_v.contiguous().view(torch.uint8).reshape(-1)
            meta = _BufMeta(pk.numel(), pv.numel(), 0, 0, False, k_shape, v_shape)
            flat = torch.cat([pk, pv])

        else:  # local per-tensor symmetric — quantcp packed scale, no CPU sync
            combined = torch.cat([k.contiguous().reshape(-1), v.contiguous().reshape(-1)])
            q_flat, scale = _quantize_local(combined)
            packed = _pack(q_flat, scale).view(torch.uint8)
            meta = _BufMeta(k.numel(), v.numel(), 0, 0, False, k_shape, v_shape, packed_local=True)
            flat = packed

    else:  # INT4 or INT2 — KIVI-style asymmetric per-group
        pack_factor = 8 // bit_width
        pack_fn = _pack_int4 if bit_width == 4 else _pack_int2

        # KIVI layout:
        #   K: transpose [N_rows, D] → [D, N_rows] for per-channel quantization
        #      (K has channel-wise outliers; groups along N_rows capture token variance
        #       within each head-dim channel)
        #   V: keep [N_rows, D] for per-token quantization
        #      (V has token-wise outliers; groups along D capture dim variance per token)
        D = k.shape[-1]
        k_flat = k.reshape(-1, D)            # [N_rows, D]
        v_flat = v.reshape(-1, D)            # [N_rows, D]
        k_t = k_flat.t().contiguous()        # [D, N_rows]

        q_k, sc_k, z_k = _quant_asymmetric(k_t, bit_width, group_size)   # groups along N_rows
        q_v, sc_v, z_v = _quant_asymmetric(v_flat, bit_width, group_size) # groups along D

        q_k_pad, _ = _pad_to_mult(q_k, pack_factor)
        q_v_pad, _ = _pad_to_mult(q_v, pack_factor)
        pk = pack_fn(q_k_pad).reshape(-1)    # uint8
        pv = pack_fn(q_v_pad).reshape(-1)    # uint8

        sk_flat = sc_k.contiguous().reshape(-1)
        zk_flat = z_k.contiguous().reshape(-1)
        sv_flat = sc_v.contiguous().reshape(-1)
        zv_flat = z_v.contiguous().reshape(-1)

        meta = _BufMeta(
            pk.numel(), pv.numel(),
            sk_flat.numel(), sv_flat.numel(),
            True, k_shape, v_shape,
            kivi_mode=True,
        )
        flat = torch.cat([
            pk, pv,
            sk_flat.view(torch.uint8).reshape(-1),
            zk_flat.view(torch.uint8).reshape(-1),
            sv_flat.view(torch.uint8).reshape(-1),
            zv_flat.view(torch.uint8).reshape(-1),
        ])

    if _debug_enabled() and _rank0():
        bf16_bytes = (math.prod(k_shape) + math.prod(v_shape)) * 2
        print(
            f"[PQ-ENC] k={k_shape} v={v_shape} "
            f"int{bit_width}/{scaling} gs={group_size} "
            f"| total={flat.numel()}B vs bf16={bf16_bytes}B "
            f"ratio={flat.numel()/bf16_bytes:.3f}",
            flush=True,
        )

    return flat, meta


def _decode_kv(
    flat: torch.Tensor,
    meta: "_BufMeta",
    bit_width: int,
    group_size: int,
    orig_dtype: torch.dtype,
    global_scale_k: float = None,
    global_scale_v: float = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode flat uint8 buffer back to float K+V tensors."""
    pk_n = meta.pk
    pv_n = meta.pv
    sk_n = meta.sk
    sv_n = meta.sv
    k_shape = meta.k_shape
    v_shape = meta.v_shape
    D = k_shape[-1]

    offset = 0

    if bit_width == 8:
        if meta.packed_local:  # local — quantcp packed scale, no CPU sync
            packed = flat[:meta.total].view(torch.int8)
            int8_data, scale = _unpack(packed, pk_n + pv_n)
            dequant = _dequantize(int8_data, scale, orig_dtype)
            k = dequant[:pk_n].reshape(k_shape)
            v = dequant[pk_n:pk_n + pv_n].reshape(v_shape)
        else:  # global — scale was pre-shared
            q_k = flat[offset:offset + pk_n].view(torch.int8).reshape(k_shape)
            offset += pk_n
            q_v = flat[offset:offset + pv_n].view(torch.int8).reshape(v_shape)
            offset += pv_n
            k = (q_k.float() * global_scale_k).to(orig_dtype)
            v = (q_v.float() * global_scale_v).to(orig_dtype)

    else:  # INT4 or INT2
        pack_factor = 8 // bit_width
        unpack_fn = _unpack_int4 if bit_width == 4 else _unpack_int2

        if meta.kivi_mode:
            # KIVI: K was encoded as transposed [D, N_rows], V as [N_rows, D]
            N_rows = math.prod(k_shape[:-1])
            packed_k_shape = (D, (N_rows + pack_factor - 1) // pack_factor)
            packed_v_shape = (N_rows, (D + pack_factor - 1) // pack_factor)
            sc_k_shape = _scale_shape((D, N_rows), group_size)   # [D, ceil(N_rows/gs)]
            sc_v_shape = _scale_shape((N_rows, D), group_size)   # [N_rows, ceil(D/gs)]
        else:
            D_padded = ((D + pack_factor - 1) // pack_factor) * pack_factor
            packed_last = D_padded // pack_factor
            packed_k_shape = (*k_shape[:-1], packed_last)
            packed_v_shape = (*v_shape[:-1], packed_last)
            sc_k_shape = _scale_shape(k_shape, group_size)
            sc_v_shape = _scale_shape(v_shape, group_size)

        packed_k = flat[offset:offset + pk_n].reshape(packed_k_shape)
        offset += pk_n
        packed_v = flat[offset:offset + pv_n].reshape(packed_v_shape)
        offset += pv_n

        # Extract scale and zero tensors (float32 bytes)
        sk_bytes = sk_n * 4
        sv_bytes = sv_n * 4

        sc_k = flat[offset:offset + sk_bytes].view(torch.float32).reshape(sc_k_shape)
        offset += sk_bytes
        z_k  = flat[offset:offset + sk_bytes].view(torch.float32).reshape(sc_k_shape)
        offset += sk_bytes
        sc_v = flat[offset:offset + sv_bytes].view(torch.float32).reshape(sc_v_shape)
        offset += sv_bytes
        z_v  = flat[offset:offset + sv_bytes].view(torch.float32).reshape(sc_v_shape)

        if meta.kivi_mode:
            q_k_t = unpack_fn(packed_k)[..., :N_rows]   # [D, N_rows]
            q_v_f = unpack_fn(packed_v)[..., :D]         # [N_rows, D]
            k_t = _dequant_asymmetric(q_k_t, sc_k, z_k, orig_dtype, group_size, N_rows)
            v_f = _dequant_asymmetric(q_v_f, sc_v, z_v, orig_dtype, group_size, D)
            k = k_t.t().contiguous().reshape(k_shape)
            v = v_f.reshape(v_shape)
        else:
            q_k = unpack_fn(packed_k)[..., :D]
            q_v = unpack_fn(packed_v)[..., :D]
            k = _dequant_asymmetric(q_k, sc_k, z_k, orig_dtype, group_size, D)
            v = _dequant_asymmetric(q_v, sc_v, z_v, orig_dtype, group_size, D)

    if _debug_enabled() and _rank0():
        k_nan = k.isnan().any().item()
        v_nan = v.isnan().any().item()
        print(
            f"[PQ-DEC] k={tuple(k.shape)} v={tuple(v.shape)} "
            f"k_nan={k_nan} v_nan={v_nan}",
            flush=True,
        )

    return k, v


def _scale_shape(tensor_shape: tuple, group_size: int) -> tuple:
    """Return the scale tensor shape for asymmetric per-group quantisation."""
    *leading, D = tensor_shape
    if group_size > 0 and D >= group_size:
        n_groups = math.ceil(D / group_size)
        return (*leading, n_groups)
    return (*leading, 1)


def _buf_numel(k_shape: tuple, v_shape: tuple,
               bit_width: int, scaling: str, group_size: int) -> int:
    """Compute the expected flat uint8 buffer size (bytes) for planning."""
    N_k = math.prod(k_shape)
    N_v = math.prod(v_shape)

    if bit_width == 8:
        pk_n = N_k
        pv_n = N_v
        if scaling == "global":
            return pk_n + pv_n
        else:
            # quantcp packed layout: data + 4B scale, padded to alignment
            return _padded_size(pk_n + pv_n)

    pack_factor = 8 // bit_width
    D = k_shape[-1]
    N_rows = math.prod(k_shape[:-1])   # B * H_kv * n_keep

    # KIVI layout: K encoded as [D, N_rows] (transposed), V as [N_rows, D]
    pk_n = D * ((N_rows + pack_factor - 1) // pack_factor)
    pv_n = N_rows * ((D + pack_factor - 1) // pack_factor)
    # Scale K: [D, ceil(N_rows/gs)] — groups along N_rows (token axis within each channel)
    k_n_groups = math.ceil(N_rows / group_size) if (group_size > 0 and N_rows >= group_size) else 1
    # Scale V: [N_rows, ceil(D/gs)] — groups along D (dim axis within each token)
    v_n_groups = math.ceil(D / group_size) if (group_size > 0 and D >= group_size) else 1
    sk_n = D * k_n_groups
    sv_n = N_rows * v_n_groups
    # packed data + scale_k + zero_k + scale_v + zero_v (all float32 → 4 bytes each)
    return pk_n + pv_n + (sk_n + sk_n + sv_n + sv_n) * 4


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_HYBRID_CONFIG: dict = {
    # Press configuration
    "press_scorer": "lagkv",
    "compression_ratio": 0.5,
    "preserve_lb_chunks": True,
    # LagKVPress params (used when press_scorer="lagkv")
    "lagkv_n_sink":  4,
    "lagkv_lag_size": 128,
    # Quantisation configuration
    "quant_bits":    8,        # 8, 4, or 2
    "quant_scaling": "local",  # "global" (INT8 only) or "local"
    "group_size":    32,       # for INT4/INT2 per-group; ignored for INT8
    # Global scale cache (computed once before the ring loop; reset per prefill)
    "_global_scale_k": None,   # float or None
    "_global_scale_v": None,   # float or None
}

_HYBRID_ENABLED = False
_ORIG_RING_ATTN = None
_ORIG_ALLTOALL_FUNCS: dict = {}
_RING_CALL_COUNT = 0
_ACTIVE_CALL_ID = None


def _log_enabled() -> bool:
    return os.environ.get("LONGBENCH_LOG_KV_PRESS", "0") == "1"


def _debug_enabled() -> bool:
    return os.environ.get("HYBRID_DEBUG", "0") == "1"


def _rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _log(msg: str) -> None:
    if not _log_enabled():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    print(f"[PRESS-QUANT][r{rank}] {msg}", flush=True)


def _dbg(msg: str) -> None:
    if not _debug_enabled():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    print(f"[PQ-DBG][r{rank}] {msg}", flush=True)


def _get_layer_id() -> int:
    if _ACTIVE_CALL_ID is not None:
        return int(_ACTIVE_CALL_ID)
    return int(_RING_CALL_COUNT)


# ---------------------------------------------------------------------------
# Press scorer builder
# ---------------------------------------------------------------------------

def _build_scorer() -> tuple[Callable, dict]:
    scorer = _HYBRID_CONFIG["press_scorer"]
    if scorer == "lagkv":
        return _lagkv_scores, {
            "n_sink":   int(_HYBRID_CONFIG["lagkv_n_sink"]),
            "lag_size": int(_HYBRID_CONFIG["lagkv_lag_size"]),
        }
    else:
        raise ValueError(f"Unknown press_scorer: {scorer!r}")


# ---------------------------------------------------------------------------
# Global-scale initialisation (INT8 global mode only)
# ---------------------------------------------------------------------------

def _ensure_global_scales(k: torch.Tensor, v: torch.Tensor, pg) -> tuple[float, float]:
    """Return (scale_k, scale_v). Lazily compute via all_reduce on first call per prefill."""
    sk = _HYBRID_CONFIG["_global_scale_k"]
    sv = _HYBRID_CONFIG["_global_scale_v"]
    if sk is not None and sv is not None:
        return float(sk), float(sv)

    # Compute global max across all CP ranks — safe here because all ranks
    # call this synchronously at the top of the patched ring attention.
    rank = dist.get_rank(pg) if dist.is_initialized() else 0
    mk = torch.tensor([k.abs().max().item()], device=k.device, dtype=torch.float32)
    mv = torch.tensor([v.abs().max().item()], device=v.device, dtype=torch.float32)
    if dist.is_initialized():
        dist.all_reduce(mk, op=dist.ReduceOp.MAX, group=pg)
        dist.all_reduce(mv, op=dist.ReduceOp.MAX, group=pg)
    sk = (mk.item() / 127.0) + 1e-12
    sv = (mv.item() / 127.0) + 1e-12
    _HYBRID_CONFIG["_global_scale_k"] = sk
    _HYBRID_CONFIG["_global_scale_v"] = sv
    if rank == 0:
        print(f"[PRESS-QUANT] Global scales: k={sk:.6f}, v={sv:.6f}", flush=True)
    return sk, sv


def reset_hybrid_global_scales():
    """Clear cached global scales (call before each prefill in global mode)."""
    _HYBRID_CONFIG["_global_scale_k"] = None
    _HYBRID_CONFIG["_global_scale_v"] = None


# ---------------------------------------------------------------------------
# AllToAll rotater patch (handles variable-size uint8 flat buffers)
# ---------------------------------------------------------------------------

def _patch_alltoall_rotater():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    key_ex = "_PQHYBRID_exchange_buffers"
    key_nb = "_PQHYBRID_next_buffer"

    if key_ex not in _ORIG_ALLTOALL_FUNCS:
        _ORIG_ALLTOALL_FUNCS[key_ex] = _AllToAllRotater.exchange_buffers
    if key_nb not in _ORIG_ALLTOALL_FUNCS:
        _ORIG_ALLTOALL_FUNCS[key_nb] = _AllToAllRotater.next_buffer

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        if not _HYBRID_ENABLED:
            return _ORIG_ALLTOALL_FUNCS[key_ex](self, curr_buffer)

        layer = _get_layer_id()
        if getattr(self, "_pq_layer", None) != layer:
            self._pq_layer = layer
            self._pq_step = 0
            self._pq_flat = None

        step = getattr(self, "_pq_step", 0)
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]

        if step == 0:
            send_flat = curr_buffer.contiguous().reshape(-1)
        else:
            _pq = getattr(self, "_pq_flat", None)
            send_flat = _pq if _pq is not None else curr_buffer.contiguous().reshape(-1)

        self._buffer = fc_ops.permute_tensor(send_flat, dsts, self._pg)
        self._pq_flat = send_flat
        self._pq_step = step + 1
        _log(f"a2a_send layer={layer} step={step} numel={send_flat.numel()} "
             f"dtype={send_flat.dtype}")

    def patched_next_buffer(self) -> torch.Tensor:
        layer = _get_layer_id()
        if getattr(self, "_pq_layer", None) != layer:
            return _ORIG_ALLTOALL_FUNCS[key_nb](self)

        assert self._buffer is not None
        recv = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer
        self._pq_flat = recv.contiguous()
        _log(f"a2a_recv layer={layer} numel={recv.numel()} dtype={recv.dtype}")
        return self._pq_flat

    _AllToAllRotater.exchange_buffers = patched_exchange_buffers
    _AllToAllRotater.next_buffer = patched_next_buffer


def _restore_alltoall_rotater():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return
    orig_ex = _ORIG_ALLTOALL_FUNCS.pop("_PQHYBRID_exchange_buffers", None)
    orig_nb = _ORIG_ALLTOALL_FUNCS.pop("_PQHYBRID_next_buffer", None)
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb


# ---------------------------------------------------------------------------
# Ring-attention patch
# ---------------------------------------------------------------------------

def _patch_ring_attention():
    global _ORIG_RING_ATTN, _ACTIVE_CALL_ID, _RING_CALL_COUNT
    import torch.distributed.tensor.experimental._attention as attn_mod
    from torch.distributed.tensor.experimental._attention import (
        _CausalBehavior,
        _SDPAMerger,
        _cp_options,
        _create_rotater,
        _is_causal_behavior,
    )

    if _ORIG_RING_ATTN is None:
        _ORIG_RING_ATTN = attn_mod._templated_ring_attention

    try:
        from torch.distributed.tensor.experimental._attention import _AllGatherRotater
        _HAS_ALLGATHER_CLASS = True
    except ImportError:
        _AllGatherRotater = None
        _HAS_ALLGATHER_CLASS = False

    def patched_ring_attention(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
        global _ACTIVE_CALL_ID, _RING_CALL_COUNT

        if not _HYBRID_ENABLED:
            return _ORIG_RING_ATTN(group, seq_dim, op, query, key, value, is_causal, **kwargs)

        if is_causal and query.size(2) != key.size(2):
            raise NotImplementedError("is_causal requires equal query and context seq lengths")
        if not is_causal and _cp_options.enable_load_balance:
            raise RuntimeError("Load balancing requires is_causal=True")

        pg = _resolve_process_group(group)
        assert isinstance(pg, dist.ProcessGroup)
        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)

        key = key.contiguous()
        value = value.contiguous()
        orig_dtype = key.dtype

        bit_width   = int(_HYBRID_CONFIG["quant_bits"])
        scaling     = str(_HYBRID_CONFIG["quant_scaling"])
        group_size  = int(_HYBRID_CONFIG["group_size"])
        comp_ratio  = float(_HYBRID_CONFIG["compression_ratio"])
        preserve_lb = (
            bool(_HYBRID_CONFIG["preserve_lb_chunks"])
            and bool(_cp_options.enable_load_balance)
        )

        # --- INT8 global: obtain shared scale before ring loop (all_reduce safe here) ---
        gsk, gsv = None, None
        if bit_width == 8 and scaling == "global":
            gsk, gsv = _ensure_global_scales(key, value, pg)

        scorer_fn, scorer_kwargs = _build_scorer()

        call_id = _RING_CALL_COUNT
        _ACTIVE_CALL_ID = call_id
        try:
            _log(
                f"ring_enter call_id={call_id} scorer={_HYBRID_CONFIG['press_scorer']} "
                f"ratio={comp_ratio} quant=int{bit_width}/{scaling} "
                f"q={tuple(query.shape)} k={tuple(key.shape)} v={tuple(value.shape)}"
            )

            # --- Press: select n_keep tokens for communication ---
            send_key, send_value, press_meta = select_kv_by_scoring(
                key, value,
                seq_dim=seq_dim,
                compression_ratio=comp_ratio,
                scorer_fn=scorer_fn,
                scorer_kwargs=scorer_kwargs,
                preserve_load_balance_chunks=preserve_lb,
            )
            send_k_shape = tuple(send_key.shape)
            send_v_shape = tuple(send_value.shape)

            # --- Quant: encode pressed KV into flat uint8 buffer ---
            # Compute expected receive-buffer size (same for all ranks).
            expected_numel = _buf_numel(send_k_shape, send_v_shape,
                                        bit_width, scaling, group_size)

            flat_send, send_meta = _encode_kv(
                send_key, send_value,
                bit_width=bit_width, scaling=scaling, group_size=group_size,
                global_scale_k=gsk, global_scale_v=gsv,
            )

            _log(
                f"ring_encoded call_id={call_id} "
                f"press_keeps={press_meta['segment_keeps']} "
                f"send_k={send_k_shape} send_v={send_v_shape} "
                f"flat_numel={flat_send.numel()} expected={expected_numel}"
            )
            assert flat_send.numel() == expected_numel, (
                f"Encode size mismatch: got {flat_send.numel()}, expected {expected_numel}"
            )

            # Flush pending GPU ops from scoring/selection before NCCL.
            torch.cuda.synchronize()

            sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=seq_dim)
            rotater = _create_rotater(pg, 2)
            rest = []
            recv_flat = None   # last received uint8 buffer (forwarded unchanged on next hop)

            # AllGather rotater gathers all ranks' data in one shot at i=0 and then
            # only increments an index on subsequent exchange_buffers calls — the
            # argument after i=0 is ignored.  AllToAll rotater relays one rank's data
            # per step and requires re-encoding the forwarded buffer at each hop.
            use_allgather = _HAS_ALLGATHER_CLASS and isinstance(rotater, _AllGatherRotater)

            if call_id == 0 and _rank0():
                print(
                    f"[PRESS-QUANT][FIRST-CALL] "
                    f"scorer={_HYBRID_CONFIG['press_scorer']} ratio={comp_ratio} "
                    f"int{bit_width}/{scaling} gs={group_size} "
                    f"rotater={'allgather' if use_allgather else 'alltoall'} "
                    f"world={size} rank={rank} "
                    f"q={tuple(query.shape)} k={tuple(key.shape)} v={tuple(value.shape)} "
                    f"send_k={send_k_shape} flat_numel={flat_send.numel()}",
                    flush=True,
                )

            for i in range(size):
                # --- Receive remote quantised+pressed KV (i > 0) ---
                if i > 0:
                    recv_flat = rotater.next_buffer()
                    _log(f"ring_recv call_id={call_id} iter={i} recv_numel={recv_flat.numel()}")
                    curr_key, curr_value = _decode_kv(
                        recv_flat, send_meta,
                        bit_width=bit_width, group_size=group_size,
                        orig_dtype=orig_dtype,
                        global_scale_k=gsk, global_scale_v=gsv,
                    )
                else:
                    # i=0 local step: use FULL float KV for correct causal attention.
                    curr_key = key
                    curr_value = value

                # --- Send into the ring (i < size-1) ---
                if i < (size - 1):
                    if use_allgather:
                        # AllGather: exchange_buffers performs the all_gather only on the
                        # first call (i=0).  Subsequent calls merely increment the rotater's
                        # internal chunk index — the buffer argument is ignored.  Always pass
                        # flat_send to reuse the encoded payload.
                        kv_to_send = flat_send
                    elif i == 0:
                        # AllToAll first hop: send our own quantised+pressed KV.
                        kv_to_send = flat_send
                    else:
                        # AllToAll subsequent hops: forward the received uint8 payload
                        # unchanged.
                        # Re-encoding from decoded floats would accumulate an extra
                        # quantization round-trip at every hop (error × (size-1) for
                        # the last recipient); forwarding raw bytes avoids this entirely.
                        kv_to_send = recv_flat
                    _log(
                        f"ring_send call_id={call_id} iter={i} rotate={'ag' if use_allgather else 'a2a'} "
                        f"numel={kv_to_send.numel()} dtype={kv_to_send.dtype}"
                    )
                    rotater.exchange_buffers(kv_to_send)

                # --- Causal behavior ---
                is_causal_behavior = _is_causal_behavior(
                    rank=rank, world_size=size, i=i, is_causal=is_causal
                )
                if is_causal_behavior == _CausalBehavior.SKIP:
                    _log(f"ring_skip call_id={call_id} iter={i}")
                    continue

                # --- Select q/k/v for SDPA (load-balance chunking) ---
                if i == 0 or not _cp_options.enable_load_balance or not is_causal:
                    q, k, v, partial = query, curr_key, curr_value, False
                elif i <= rank:
                    q = query
                    k = curr_key.chunk(2, dim=2)[0]
                    v = curr_value.chunk(2, dim=2)[0]
                    partial = False
                else:
                    q = query.chunk(2, dim=2)[1]
                    k, v = curr_key, curr_value
                    partial = True

                k_attn, v_attn = _maybe_expand_kv_heads(q, k, v)
                _log(
                    f"ring_attn call_id={call_id} iter={i} partial={partial} "
                    f"q={tuple(q.shape)} k={tuple(k_attn.shape)} v={tuple(v_attn.shape)}"
                )
                out, logsumexp, *rest = op(
                    q, k_attn, v_attn,
                    is_causal=is_causal_behavior.value,
                    **kwargs,
                )
                sdpa_merger.step(out, logsumexp, partial)

            return *sdpa_merger.results(), *rest

        finally:
            _ACTIVE_CALL_ID = None
            _RING_CALL_COUNT += 1

    attn_mod._templated_ring_attention = patched_ring_attention


def _restore_ring_attention():
    global _ORIG_RING_ATTN
    if _ORIG_RING_ATTN is None:
        return
    import torch.distributed.tensor.experimental._attention as attn_mod
    attn_mod._templated_ring_attention = _ORIG_RING_ATTN
    _ORIG_RING_ATTN = None


# ---------------------------------------------------------------------------
# Enable / disable
# ---------------------------------------------------------------------------

def _apply_config(
    press_scorer: str,
    compression_ratio: float,
    preserve_lb_chunks: bool,
    quant_bits: int,
    quant_scaling: str,
    group_size: int,
    **press_kwargs,
):
    global _HYBRID_ENABLED
    if press_scorer != "lagkv":
        raise ValueError("Only LagKV scoring is supported")
    assert quant_bits in (2, 4, 8), f"quant_bits must be 2, 4, or 8, got {quant_bits}"
    assert quant_scaling in ("global", "local"), \
        f"quant_scaling must be 'global' or 'local', got {quant_scaling!r}"
    if quant_scaling == "global" and quant_bits != 8:
        raise ValueError("quant_scaling='global' is only supported for INT8")

    _HYBRID_CONFIG.update({
        "press_scorer":      press_scorer,
        "compression_ratio": float(compression_ratio),
        "preserve_lb_chunks": bool(preserve_lb_chunks),
        "quant_bits":        int(quant_bits),
        "quant_scaling":     quant_scaling,
        "group_size":        int(group_size),
        # Clear cached global scales for the new config
        "_global_scale_k":   None,
        "_global_scale_v":   None,
    })
    for k, v in press_kwargs.items():
        _HYBRID_CONFIG[k] = v

    _HYBRID_ENABLED = True

    if _rank0():
        print(
            f"[PRESS-QUANT] Enabled: "
            f"press={press_scorer} ratio={compression_ratio:.4f} "
            f"quant=INT{quant_bits}/{quant_scaling} group_size={group_size} "
            f"preserve_lb_chunks={preserve_lb_chunks}",
            flush=True,
        )


def disable_press_quant_hybrid():
    global _HYBRID_ENABLED
    _HYBRID_ENABLED = False
    if _rank0():
        print("[PRESS-QUANT] Disabled", flush=True)


# --- LagKVPress variants ---

def enable_lagkv_int8_hybrid(
    compression_ratio: float = 0.5,
    preserve_lb_chunks: bool = True,
    quant_scaling: str = "local",
    n_sink: int = 4,
    lag_size: int = 128,
):
    _apply_config("lagkv", compression_ratio, preserve_lb_chunks,
                  8, quant_scaling, 0,
                  lagkv_n_sink=n_sink,
                  lagkv_lag_size=lag_size)


def enable_lagkv_int4_hybrid(
    compression_ratio: float = 0.5,
    preserve_lb_chunks: bool = True,
    group_size: int = 16,   # KIVI default for INT4
    n_sink: int = 4,
    lag_size: int = 128,
):
    _apply_config("lagkv", compression_ratio, preserve_lb_chunks,
                  4, "local", group_size,
                  lagkv_n_sink=n_sink,
                  lagkv_lag_size=lag_size)


def enable_lagkv_int2_hybrid(
    compression_ratio: float = 0.5,
    preserve_lb_chunks: bool = True,
    group_size: int = 8,    # KIVI default for INT2
    n_sink: int = 4,
    lag_size: int = 128,
):
    _apply_config("lagkv", compression_ratio, preserve_lb_chunks,
                  2, "local", group_size,
                  lagkv_n_sink=n_sink,
                  lagkv_lag_size=lag_size)


# ---------------------------------------------------------------------------
# PressQuantHybridTransform — CommTransform adapter
# ---------------------------------------------------------------------------
# The press+quant hybrid is implemented entirely inside the patched ring
# attention function.  The CommTransform pre/post hooks (used by INT8/INT4
# quant alone) are NOT needed here — pre/post are no-ops.  The transform
# class exists only to provide the setup/cleanup/ensure_active lifecycle
# that the benchmark harness expects.

class PressQuantHybridTransform(CommTransform):
    """
    CommTransform adapter for the Press+Quant hybrid.

    Combines a token-eviction press scorer with KV quantisation to reduce
    both the number of tokens AND the bits-per-element communicated over the
    CP ring.

    Usage::

        t = PressQuantHybridTransform(
            press_scorer="lagkv",
            compression_ratio=0.5,
            quant_bits=8,
            quant_scaling="local",
        )
        t.setup()
        with apply_transform(t):
            outputs = model(input_ids, ...)
        t.cleanup()

    Parameters
    ----------
    press_scorer : str
        Token-importance scorer for LagKV.
    compression_ratio : float
        Fraction of KV tokens to *remove* before ring communication.
    quant_bits : int
        Quantisation bit-width: 8, 4, or 2.
    quant_scaling : str
        "global" (INT8 only, one shared scale computed via all_reduce) or
        "local" (per-tensor rank-local scale, no sync needed).
    group_size : int
        For INT4/INT2: number of elements per quantisation group along the
        head-dim axis. Ignored for INT8.  Default 32.
    preserve_lb_chunks : bool
        Apply press scoring independently to each half-chunk so PyTorch CP's
        ``chunk(2, dim=2)`` load-balance logic stays valid.
    **press_kwargs
        Additional scorer-specific parameters forwarded to ``_apply_config``
        For example, lagkv_lag_size.
    """

    def __init__(
        self,
        press_scorer: str = "lagkv",
        compression_ratio: float = 0.5,
        quant_bits: int = 8,
        quant_scaling: str = "local",
        group_size: int = 32,
        preserve_lb_chunks: bool = True,
        **press_kwargs,
    ):
        self.press_scorer = press_scorer
        self.compression_ratio = float(compression_ratio)
        self.quant_bits = int(quant_bits)
        self.quant_scaling = quant_scaling
        self.group_size = int(group_size)
        self.preserve_lb_chunks = bool(preserve_lb_chunks)
        self.press_kwargs = press_kwargs
        self._runtime_active = False

    def _enable(self):
        _apply_config(
            self.press_scorer,
            self.compression_ratio,
            self.preserve_lb_chunks,
            self.quant_bits,
            self.quant_scaling,
            self.group_size,
            **self.press_kwargs,
        )

    def setup(self):
        """Install the ring-attention and alltoall-rotater patches."""
        self._enable()
        _patch_ring_attention()
        _patch_alltoall_rotater()
        self._runtime_active = True
        if _rank0():
            print(
                f"[PRESS-QUANT] Ready: "
                f"press={self.press_scorer} ratio={self.compression_ratio:.4f} "
                f"INT{self.quant_bits}/{self.quant_scaling}",
                flush=True,
            )

    def cleanup(self):
        """Remove the ring-attention and alltoall-rotater patches."""
        disable_press_quant_hybrid()
        _restore_ring_attention()
        _restore_alltoall_rotater()
        self._runtime_active = False

    def ensure_active(self):
        if self._runtime_active:
            return
        self._enable()
        _patch_ring_attention()
        _patch_alltoall_rotater()
        self._runtime_active = True

    def suspend_for_decode(self):
        if not self._runtime_active:
            return
        disable_press_quant_hybrid()
        _restore_ring_attention()
        _restore_alltoall_rotater()
        self._runtime_active = False

    # CommTransform hooks are no-ops — quantisation is embedded in the
    # ring attention patch, not in the fc.py collective wrappers.
    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def make_lagkv_int8_hybrid(
    compression_ratio: float = 0.5,
    preserve_lb_chunks: bool = True,
    quant_scaling: str = "local",
    n_sink: int = 4,
    lag_size: int = 128,
) -> PressQuantHybridTransform:
    """LagKVPress + INT8 quantisation hybrid."""
    return PressQuantHybridTransform(
        press_scorer="lagkv",
        compression_ratio=compression_ratio,
        quant_bits=8,
        quant_scaling=quant_scaling,
        preserve_lb_chunks=preserve_lb_chunks,
        lagkv_n_sink=n_sink,
        lagkv_lag_size=lag_size,
    )


def make_lagkv_int4_hybrid(
    compression_ratio: float = 0.5,
    preserve_lb_chunks: bool = True,
    group_size: int = 16,   # KIVI default for INT4
    n_sink: int = 4,
    lag_size: int = 128,
) -> PressQuantHybridTransform:
    """LagKVPress + INT4 quantisation hybrid."""
    return PressQuantHybridTransform(
        press_scorer="lagkv",
        compression_ratio=compression_ratio,
        quant_bits=4,
        quant_scaling="local",
        group_size=group_size,
        preserve_lb_chunks=preserve_lb_chunks,
        lagkv_n_sink=n_sink,
        lagkv_lag_size=lag_size,
    )


def make_lagkv_int2_hybrid(
    compression_ratio: float = 0.5,
    preserve_lb_chunks: bool = True,
    group_size: int = 8,    # KIVI default for INT2
    n_sink: int = 4,
    lag_size: int = 128,
) -> PressQuantHybridTransform:
    """LagKVPress + INT2 quantisation hybrid."""
    return PressQuantHybridTransform(
        press_scorer="lagkv",
        compression_ratio=compression_ratio,
        quant_bits=2,
        quant_scaling="local",
        group_size=group_size,
        preserve_lb_chunks=preserve_lb_chunks,
        lagkv_n_sink=n_sink,
        lagkv_lag_size=lag_size,
    )
