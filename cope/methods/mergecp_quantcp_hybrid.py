"""Merge-cp+Q merges adjacent KV pairs on the GPU and packs the result as INT8.

Data flow per ring step (i>0, sending to / receiving from a neighbor):

  1. merge   : pairwise-merge local KV -> reduced token count [B, H_kv, n_kept, D]
               (merge_kv.apply_kv_merge; sink/lag tokens protected, load-balance
               chunk boundaries preserved)
  2. quant   : pack merged K+V into a single flat int8 buffer with an embedded
               rank-local scale (quantcp._quantize_local + _pack)
  3. ring    : send flat buffer, receive neighbor's flat buffer
  4. dequant : unpack + dequantize -> float K, V  [B, H_kv, n_kept, D]
  5. attend  : SDPA with the remote KV

At i=0 (local step), the full unmerged float KV is used for correct causal
self-attention -- only the *communication* payload is merged+quantized.

Communication cost relative to BF16 baseline:
  (1 - compression_ratio) tokens kept x 0.5 bytes/elem (INT8 vs BF16)
  e.g. compression_ratio=0.5 -> ~25% of baseline payload bytes.

Usage::

    t = make_merge_quant_allgpu_hybrid(compression_ratio=0.5, n_sink=16, lag_size=128)
    t.setup()
    with apply_transform(t):
        outputs = model(input_ids, ...)
    t.cleanup()
"""

import os

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc_ops

from cope.utils.comm_transform import CommTransform
from cope.methods.evictcp import _maybe_expand_kv_heads, _resolve_process_group
from cope.methods.mergecp import apply_kv_merge
from cope.methods.quantcp import _quantize_local, _dequantize, _pack, _unpack, _padded_size


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_MERGE_QUANT_CONFIG: dict = {
    "compression_ratio": 0.5,
    "n_sink": 16,
    "lag_size": 128,
    "preserve_lb_chunks": True,
}

_MERGE_QUANT_ENABLED = False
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
    print(f"[MERGE-QUANT-ALLGPU][r{rank}] {msg}", flush=True)


def _get_layer_id() -> int:
    if _ACTIVE_CALL_ID is not None:
        return int(_ACTIVE_CALL_ID)
    return int(_RING_CALL_COUNT)


# ---------------------------------------------------------------------------
# Encode / decode: merged K+V <-> packed int8 buffer (quantcp format)
# ---------------------------------------------------------------------------

def _encode_merged_kv(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Pack merged K+V into a single flat int8 buffer with an embedded scale."""
    combined = torch.cat([k.contiguous().reshape(-1), v.contiguous().reshape(-1)])
    q_flat, scale = _quantize_local(combined)
    return _pack(q_flat, scale)


def _decode_merged_kv(
    flat: torch.Tensor,
    n_k: int,
    n_v: int,
    k_shape: tuple,
    v_shape: tuple,
    orig_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    int8_data, scale = _unpack(flat, n_k + n_v)
    dequant = _dequantize(int8_data, scale, orig_dtype)
    k = dequant[:n_k].reshape(k_shape)
    v = dequant[n_k:].reshape(v_shape)
    return k, v


# ---------------------------------------------------------------------------
# AllToAll rotater patch (forward raw int8 bytes between hops, like press_quant)
# ---------------------------------------------------------------------------

def _patch_alltoall_rotater() -> None:
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    key_ex = "_MERGEQUANTALLGPU_exchange_buffers"
    key_nb = "_MERGEQUANTALLGPU_next_buffer"

    if key_ex not in _ORIG_ALLTOALL_FUNCS:
        _ORIG_ALLTOALL_FUNCS[key_ex] = _AllToAllRotater.exchange_buffers
    if key_nb not in _ORIG_ALLTOALL_FUNCS:
        _ORIG_ALLTOALL_FUNCS[key_nb] = _AllToAllRotater.next_buffer

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        if not _MERGE_QUANT_ENABLED:
            return _ORIG_ALLTOALL_FUNCS[key_ex](self, curr_buffer)

        layer = _get_layer_id()
        if getattr(self, "_mqa_layer", None) != layer:
            self._mqa_layer = layer
            self._mqa_step = 0
            self._mqa_flat = None

        step = getattr(self, "_mqa_step", 0)
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]

        if step == 0:
            send_flat = curr_buffer.contiguous().reshape(-1)
        else:
            cached = getattr(self, "_mqa_flat", None)
            send_flat = cached if cached is not None else curr_buffer.contiguous().reshape(-1)

        self._buffer = fc_ops.permute_tensor(send_flat, dsts, self._pg)
        self._mqa_flat = send_flat
        self._mqa_step = step + 1
        _log(f"a2a_send layer={layer} step={step} numel={send_flat.numel()}")

    def patched_next_buffer(self) -> torch.Tensor:
        layer = _get_layer_id()
        if getattr(self, "_mqa_layer", None) != layer:
            return _ORIG_ALLTOALL_FUNCS[key_nb](self)

        assert self._buffer is not None
        recv = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer
        self._mqa_flat = recv.contiguous()
        _log(f"a2a_recv layer={layer} numel={recv.numel()}")
        return self._mqa_flat

    _AllToAllRotater.exchange_buffers = patched_exchange_buffers
    _AllToAllRotater.next_buffer = patched_next_buffer


def _restore_alltoall_rotater() -> None:
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return
    orig_ex = _ORIG_ALLTOALL_FUNCS.pop("_MERGEQUANTALLGPU_exchange_buffers", None)
    orig_nb = _ORIG_ALLTOALL_FUNCS.pop("_MERGEQUANTALLGPU_next_buffer", None)
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb


# ---------------------------------------------------------------------------
# Ring-attention patch
# ---------------------------------------------------------------------------

def _patch_ring_attention() -> None:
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

        if not _MERGE_QUANT_ENABLED:
            return _ORIG_RING_ATTN(group, seq_dim, op, query, key, value, is_causal, **kwargs)

        pg = _resolve_process_group(group)
        assert isinstance(pg, dist.ProcessGroup), "process group must be single dimension"
        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)

        key = key.contiguous()
        value = value.contiguous()
        orig_dtype = key.dtype

        cfg = _MERGE_QUANT_CONFIG
        preserve_lb = bool(cfg["preserve_lb_chunks"]) and bool(_cp_options.enable_load_balance)

        call_id = _RING_CALL_COUNT
        _ACTIVE_CALL_ID = call_id
        try:
            _log(
                f"ring_enter call_id={call_id} cr={cfg['compression_ratio']} "
                f"q={tuple(query.shape)} k={tuple(key.shape)} v={tuple(value.shape)}"
            )

            # --- Merge: pairwise-reduce local KV before quantizing for the ring ---
            send_key, send_value = apply_kv_merge(
                key,
                value,
                compression_ratio=float(cfg["compression_ratio"]),
                n_sink=int(cfg["n_sink"]),
                lag_size=int(cfg["lag_size"]),
                preserve_lb=preserve_lb,
                rank=rank,
                size=size,
            )
            send_k_shape = tuple(send_key.shape)
            send_v_shape = tuple(send_value.shape)
            n_k, n_v = send_key.numel(), send_value.numel()

            # --- Quant: pack merged K+V into a flat int8 buffer ---
            flat_send = _encode_merged_kv(send_key, send_value)
            expected_numel = _padded_size(n_k + n_v)
            assert flat_send.numel() == expected_numel, (
                f"merge_quant encode size mismatch: "
                f"got {flat_send.numel()}, expected {expected_numel}"
            )

            if call_id == 0 and _rank0():
                bf16_bytes = (key.numel() + value.numel()) * 2
                print(
                    f"[MERGE-QUANT-ALLGPU][FIRST-CALL] cr={cfg['compression_ratio']} "
                    f"k={tuple(key.shape)}->{send_k_shape} "
                    f"v={tuple(value.shape)}->{send_v_shape} "
                    f"flat={flat_send.numel()}B vs bf16={bf16_bytes}B "
                    f"comm_ratio={flat_send.numel() / max(1, bf16_bytes):.3f} "
                    f"dtype={orig_dtype}",
                    flush=True,
                )

            torch.cuda.synchronize()

            sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=seq_dim)
            rotater = _create_rotater(pg, 2)
            rest = []
            recv_flat = None
            use_allgather = _HAS_ALLGATHER_CLASS and isinstance(rotater, _AllGatherRotater)

            for i in range(size):
                if i > 0:
                    recv_flat = rotater.next_buffer()
                    curr_key, curr_value = _decode_merged_kv(
                        recv_flat, n_k, n_v, send_k_shape, send_v_shape, orig_dtype
                    )
                else:
                    # i=0 local step: full unmerged float KV for correct causal attention.
                    curr_key, curr_value = key, value

                if i < size - 1:
                    if use_allgather or i == 0:
                        kv_to_send = flat_send
                    else:
                        kv_to_send = recv_flat
                    rotater.exchange_buffers(kv_to_send)

                cb = _is_causal_behavior(rank=rank, world_size=size, i=i, is_causal=is_causal)
                if cb == _CausalBehavior.SKIP:
                    continue

                if i == 0 or not (_cp_options.enable_load_balance and is_causal):
                    q, k_, v_, partial = query, curr_key, curr_value, False
                elif i <= rank:
                    q = query
                    k_ = curr_key.chunk(2, dim=seq_dim)[0]
                    v_ = curr_value.chunk(2, dim=seq_dim)[0]
                    partial = False
                else:
                    q = query.chunk(2, dim=seq_dim)[1]
                    k_, v_, partial = curr_key, curr_value, True

                k_attn, v_attn = _maybe_expand_kv_heads(q, k_, v_)
                _log(
                    f"ring_attn call_id={call_id} iter={i} partial={partial} "
                    f"q={tuple(q.shape)} k={tuple(k_attn.shape)} v={tuple(v_attn.shape)}"
                )
                out, lse, *rest = op(q, k_attn, v_attn, is_causal=cb.value, **kwargs)
                sdpa_merger.step(out, lse, partial)

            return *sdpa_merger.results(), *rest
        finally:
            _ACTIVE_CALL_ID = None
            _RING_CALL_COUNT += 1

    attn_mod._templated_ring_attention = patched_ring_attention


def _restore_ring_attention() -> None:
    global _ORIG_RING_ATTN
    if _ORIG_RING_ATTN is None:
        return
    import torch.distributed.tensor.experimental._attention as attn_mod
    attn_mod._templated_ring_attention = _ORIG_RING_ATTN
    _ORIG_RING_ATTN = None


# ---------------------------------------------------------------------------
# Enable / disable
# ---------------------------------------------------------------------------

def enable_merge_quant_allgpu_hybrid(
    compression_ratio: float = 0.5,
    n_sink: int = 16,
    lag_size: int = 128,
    preserve_lb_chunks: bool = True,
) -> None:
    global _MERGE_QUANT_ENABLED
    _MERGE_QUANT_CONFIG.update({
        "compression_ratio": float(compression_ratio),
        "n_sink": int(n_sink),
        "lag_size": int(lag_size),
        "preserve_lb_chunks": bool(preserve_lb_chunks),
    })
    _MERGE_QUANT_ENABLED = True
    if _rank0():
        print(
            f"[MERGE-QUANT-ALLGPU] Enabled: cr={compression_ratio:.4f} "
            f"n_sink={n_sink} lag={lag_size} preserve_lb={preserve_lb_chunks} "
            f"quant=packed-int8",
            flush=True,
        )


def disable_merge_quant_allgpu_hybrid() -> None:
    global _MERGE_QUANT_ENABLED
    _MERGE_QUANT_ENABLED = False
    if _rank0():
        print("[MERGE-QUANT-ALLGPU] Disabled", flush=True)


def merge_quant_allgpu_hybrid_enabled() -> bool:
    return _MERGE_QUANT_ENABLED


# ---------------------------------------------------------------------------
# CommTransform wrapper + factory
# ---------------------------------------------------------------------------

class MergeQuantAllgpuHybridTransform(CommTransform):
    """CommTransform for the MergeKV + packed-INT8-quant hybrid.

    Parameters
    ----------
    compression_ratio : float
        Fraction of mergeable KV tokens pairwise-merged away before the
        merged KV is quantized and sent over the ring (same role as in
        merge_kv.MergeKVTransform).
    n_sink, lag_size : int
        Sink/lag token counts protected from merging.
    preserve_lb_chunks : bool
        Merge each load-balance half independently so PyTorch CP's
        ``chunk(2, dim=2)`` logic stays valid.
    """

    def __init__(
        self,
        compression_ratio: float = 0.5,
        n_sink: int = 16,
        lag_size: int = 128,
        preserve_lb_chunks: bool = True,
    ):
        self.compression_ratio = float(compression_ratio)
        self.n_sink = int(n_sink)
        self.lag_size = int(lag_size)
        self.preserve_lb_chunks = bool(preserve_lb_chunks)
        self._runtime_active = False

    def _enable(self) -> None:
        enable_merge_quant_allgpu_hybrid(
            compression_ratio=self.compression_ratio,
            n_sink=self.n_sink,
            lag_size=self.lag_size,
            preserve_lb_chunks=self.preserve_lb_chunks,
        )

    def setup(self) -> None:
        self._enable()
        _patch_ring_attention()
        _patch_alltoall_rotater()
        self._runtime_active = True
        if _rank0():
            print(f"✓ MergeKV(allGPU)+Quant ready (cr={self.compression_ratio:.2f})", flush=True)

    def cleanup(self) -> None:
        disable_merge_quant_allgpu_hybrid()
        _restore_ring_attention()
        _restore_alltoall_rotater()
        self._runtime_active = False

    def ensure_active(self) -> None:
        if self._runtime_active:
            return
        self._enable()
        _patch_ring_attention()
        _patch_alltoall_rotater()
        self._runtime_active = True

    def suspend_for_decode(self) -> None:
        if not self._runtime_active:
            return
        disable_merge_quant_allgpu_hybrid()
        _restore_ring_attention()
        _restore_alltoall_rotater()
        self._runtime_active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


def make_merge_quant_allgpu_hybrid(
    compression_ratio: float = 0.5,
    n_sink: int = 16,
    lag_size: int = 128,
    preserve_lb_chunks: bool = True,
) -> MergeQuantAllgpuHybridTransform:
    """Create a MergeKV + packed-INT8-quant hybrid transform."""
    return MergeQuantAllgpuHybridTransform(
        compression_ratio=compression_ratio,
        n_sink=n_sink,
        lag_size=lag_size,
        preserve_lb_chunks=preserve_lb_chunks,
    )
