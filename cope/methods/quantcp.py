"""Quant-cp packs INT8 KV data and a four-byte rank-local scale together.

AllGather uses one collective per layer. AllToAll uses one permutation
per ring step. Both paths unpack the scale before dequantization.

AllGather example
    from cope.methods import quantcp as qc
    from cope.utils.comm_transform import apply_transform
    from cope.utils import comm_metrics as cm

    transform = qc.make_packed_allgather_transform()
    with apply_transform(transform):
        with cm.kv_phase():
            model(...)

Usage — alltoall:
    from cope.methods import quantcp as qc

    qc.patch_alltoall_packed_quant()
    model(...)
    qc.unpatch_alltoall_packed_quant()

    # or via convenience wrapper:
    transform = qc.setup_packed_quant("alltoall")  # patches in-place, returns None
    transform = qc.setup_packed_quant("allgather") # returns PackedAllGatherQuantTransform

Env flags:
    QUANT_PACKED_DEBUG=1   → rank-0 prints per-step send/recv details
    QUANT_PACKED_ASSERT=1  → runtime assertions on scale finiteness and dequant range
"""

import os
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
import torch.cuda.nvtx as nvtx

from cope.utils.comm_transform import CommTransform

_DEBUG = os.environ.get("QUANT_PACKED_DEBUG", "0") == "1"
_ASSERT = os.environ.get("QUANT_PACKED_ASSERT", "0") == "1"

# NCCL's RING_LL kernel moves data in 8-byte data/flag word pairs. A combined
# buffer whose size isn't a multiple of this word size falls back to a
# degraded copy path for the *whole* transfer (observed ~1.8x AllGather
# slowdown when orig_numel+4 broke 8-byte alignment). Pad to 16B for margin.
_PACK_ALIGN = 16

_PACKED_ORIGINAL_FUNCTIONS: dict = {}


# ---------------------------------------------------------------------------
# Shared low-level helpers
# ---------------------------------------------------------------------------

def _quantize_local(x: torch.Tensor):
    """INT8 quantize with rank-local abs-max scale. No all_reduce — safe in ring loops."""
    nvtx.range_push("QUANT_QUANTIZE")
    try:
        x_f = x.float()
        local_max = x_f.abs().max()
        scale = (local_max / 127.0 + 1e-12).to(dtype=torch.float32)
        q = torch.clamp(torch.round(x_f / scale), -127, 127).to(torch.int8)
        return q.contiguous().view(-1), scale
    finally:
        nvtx.range_pop()


def _dequantize(q_flat: torch.Tensor, scale: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
    nvtx.range_push("QUANT_DEQUANTIZE")
    try:
        if orig_dtype in (torch.float16, torch.bfloat16):
            return q_flat.to(orig_dtype) * scale.to(orig_dtype)
        return (q_flat.float() * scale).to(orig_dtype)
    finally:
        nvtx.range_pop()


def _padded_size(orig_numel: int) -> int:
    """Total combined-buffer size: orig_numel data bytes + 4 scale bytes,
    padded up to a multiple of _PACK_ALIGN bytes."""
    raw = orig_numel + 4
    return raw + ((-raw) % _PACK_ALIGN)


def _pack(q_flat: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Append 4-byte float32 scale to end of int8 data buffer, then pad to
    _PACK_ALIGN bytes so the NCCL AllGather buffer stays word-aligned."""
    nvtx.range_push("QUANT_PACK")
    try:
        # scale may be 0-dim; reshape(1) required before view with different element size
        scale_4b = scale.to(dtype=torch.float32).reshape(1).view(torch.int8)  # [4]
        combined = torch.cat([q_flat, scale_4b])
        pad = _padded_size(q_flat.numel()) - combined.numel()
        if pad:
            combined = torch.cat([combined, combined.new_zeros(pad)])
        return combined
    finally:
        nvtx.range_pop()


def _unpack(combined: torch.Tensor, orig_numel: int):
    """Split combined int8 tensor into (int8_data[:orig_numel], float32_scale[1]).

    .clone() (not .contiguous()) is required: a 1D slice is always contiguous
    so .contiguous() does not copy, leaving a non-4-byte-aligned storage offset
    that makes view(float32) fail when orig_numel % 4 != 0.
    """
    nvtx.range_push("QUANT_UNPACK")
    try:
        return combined[:orig_numel], combined[orig_numel:orig_numel + 4].clone().view(torch.float32)
    finally:
        nvtx.range_pop()


# ---------------------------------------------------------------------------
# ALLGATHER path
# ---------------------------------------------------------------------------

class PackedAllGatherQuantTransform(CommTransform):
    """
    CommTransform for the allgather CP rotation path.

    pre():  quantize KV shard → pack scale into int8 buffer → pass combined to all_gather_tensor
    post(): wrap AsyncCollectiveTensor.wait() → unpack per-rank chunks → dequantize → concat

    The final four bytes of each shard store its scale.
    """

    _KV_OPS = frozenset({"all_gather_tensor"})

    scaling_mode = "local"

    def pre(self, op_name: str, args, kwargs, scope: dict):
        if op_name not in self._KV_OPS or not scope.get("in_kv", False):
            return args, kwargs, None

        # Identify the first fp16/bf16/fp32 tensor argument (the KV shard)
        q_args = list(args)
        tgt_idx, tgt_tensor = None, None
        for i, a in enumerate(q_args):
            if torch.is_tensor(a) and a.dtype in (torch.float16, torch.bfloat16, torch.float32):
                tgt_idx, tgt_tensor = i, a
                break
        if tgt_idx is None:
            return args, kwargs, None

        orig_dtype = tgt_tensor.dtype
        orig_shape = tgt_tensor.shape
        orig_numel = tgt_tensor.numel()

        q_flat, scale = _quantize_local(tgt_tensor)
        combined = _pack(q_flat, scale)  # [_padded_size(orig_numel)] int8

        if _DEBUG and dist.is_initialized() and dist.get_rank() == 0:
            print(
                f"[PACKED-AG][pre] shape={orig_shape} dtype={orig_dtype} "
                f"orig_numel={orig_numel} combined_numel={combined.numel()} "
                f"scale={scale.item():.6f}",
                flush=True,
            )

        q_args[tgt_idx] = combined
        token = ("ag_packed", orig_dtype, orig_shape, orig_numel)
        return tuple(q_args), kwargs, token

    def post(self, op_name: str, out, token, scope: dict):
        if token is None or token[0] != "ag_packed":
            return out
        _, orig_dtype, orig_shape, orig_numel = token
        chunk_size = _padded_size(orig_numel)  # int8 data + 4 scale bytes + alignment pad, per rank

        def _unpack_gathered(raw: torch.Tensor) -> torch.Tensor:
            # raw: flat int8, length = n_ranks * chunk_size (all_gather along dim=0)
            total = raw.numel()
            if total % chunk_size != 0:
                raise RuntimeError(
                    f"PackedAllGatherQuantTransform: gathered numel {total} "
                    f"not divisible by chunk_size {chunk_size}"
                )
            n_ranks = total // chunk_size

            nvtx.range_push("QUANT_UNPACK")
            # Vectorized unpack: reshape to (n_ranks, chunk_size) then slice
            raw_2d = raw.view(n_ranks, chunk_size)
            # Scale is the 4 bytes immediately after the data; clone for 4-byte alignment.
            # Trailing alignment-padding bytes (if any) are simply dropped.
            all_scales = raw_2d[:, orig_numel:orig_numel + 4].contiguous().view(torch.float32)  # (n_ranks, 1)
            # Int8 data: first orig_numel bytes per row (strided, .to() handles it)
            all_int8 = raw_2d[:, :orig_numel]  # (n_ranks, orig_numel)

            if _ASSERT and not torch.isfinite(all_scales).all():
                bad = (~torch.isfinite(all_scales.squeeze(-1))).nonzero(as_tuple=True)[0].tolist()
                nvtx.range_pop()  # QUANT_UNPACK
                raise RuntimeError(f"PackedAllGatherQuantTransform: non-finite scale from ranks {bad}")
            nvtx.range_pop()  # QUANT_UNPACK

            nvtx.range_push("QUANT_DEQUANTIZE")
            # Single broadcast multiply: (n_ranks, orig_numel) * (n_ranks, 1) → (n_ranks, orig_numel)
            if orig_dtype in (torch.float16, torch.bfloat16):
                dequant = all_int8.to(orig_dtype) * all_scales.to(orig_dtype)
            else:
                dequant = all_int8.float() * all_scales.float()

            result = dequant.reshape(n_ranks * orig_shape[0], *orig_shape[1:])
            nvtx.range_pop()  # QUANT_DEQUANTIZE

            if _DEBUG and dist.is_initialized() and dist.get_rank() == 0:
                print(
                    f"[PACKED-AG][post] n_ranks={n_ranks} orig_shape={orig_shape} "
                    f"result_shape={result.shape}",
                    flush=True,
                )
            return result

        # AsyncCollectiveTensor: wrap .wait() so unpack happens lazily on first next_buffer call
        if torch.is_tensor(out) and hasattr(out, "wait"):
            original_wait = out.wait

            def wait_with_unpack():
                return _unpack_gathered(original_wait())

            out.wait = wait_with_unpack
            return out

        # Synchronous tensor (unusual, but handle gracefully)
        if torch.is_tensor(out):
            return _unpack_gathered(out)

        return out


def make_packed_allgather_transform() -> PackedAllGatherQuantTransform:
    """Create a PackedAllGatherQuantTransform instance ready for use with apply_transform."""
    return PackedAllGatherQuantTransform()


# ---------------------------------------------------------------------------
# ALLTOALL path
# ---------------------------------------------------------------------------

def patch_alltoall_packed_quant() -> None:
    """
    Monkey-patch _AllToAllRotater to send packed int8+scale in a single permute_tensor.

    Ring step 0:   quantize local KV → pack → permute_tensor(combined)
    Ring step 1+:  permute_tensor(received_combined)   ← forward in-place, no re-quant
    next_buffer:   wait → unpack → dequantize → reshape → return to SDPA
    """
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    if "_AllToAllRotater_exchange_buffers_orig_packed" not in _PACKED_ORIGINAL_FUNCTIONS:
        _PACKED_ORIGINAL_FUNCTIONS["_AllToAllRotater_exchange_buffers_orig_packed"] = (
            _AllToAllRotater.exchange_buffers
        )
    if "_AllToAllRotater_next_buffer_orig_packed" not in _PACKED_ORIGINAL_FUNCTIONS:
        _PACKED_ORIGINAL_FUNCTIONS["_AllToAllRotater_next_buffer_orig_packed"] = (
            _AllToAllRotater.next_buffer
        )

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]
        step = getattr(self, "_pq_step", 0)

        if step == 0:
            orig = curr_buffer.contiguous()
            q_flat, scale = _quantize_local(orig)
            combined = _pack(q_flat, scale)  # [_padded_size(N)] int8

            # Cache shape/dtype metadata for dequantization in next_buffer
            self._pq_shape = orig.shape
            self._pq_dtype = orig.dtype
            self._pq_orig_numel = q_flat.numel()

            self._buffer = fc.permute_tensor(combined, dsts, self._pg)
            # _pq_combined is set (and overwritten) by next_buffer before step 1,
            # but initialize here so the attribute always exists on the instance
            self._pq_combined = combined

            if _DEBUG and dist.is_initialized() and dist.get_rank() == 0:
                print(
                    f"[PACKED-AT][send] step=0 shape={orig.shape} "
                    f"combined_numel={combined.numel()} scale={scale.item():.6f}",
                    flush=True,
                )
        else:
            # Forward the received packed buffer from the previous next_buffer call
            self._buffer = fc.permute_tensor(self._pq_combined, dsts, self._pg)

            if _DEBUG and dist.is_initialized() and dist.get_rank() == 0:
                print(
                    f"[PACKED-AT][send] step={step} forward "
                    f"combined_numel={self._pq_combined.numel()}",
                    flush=True,
                )

        self._pq_step = step + 1

    def patched_next_buffer(self) -> torch.Tensor:
        assert self._buffer is not None, "next_buffer called before exchange_buffers"

        combined = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer

        # Stash received packed buffer so exchange_buffers can forward it next step
        self._pq_combined = combined.contiguous()

        int8_data, scale = _unpack(self._pq_combined, self._pq_orig_numel)

        if _ASSERT:
            if not torch.isfinite(scale).all():
                raise RuntimeError("Packed alltoall quant: received non-finite scale")

        dequant = _dequantize(int8_data, scale, self._pq_dtype)

        if _ASSERT and not torch.isfinite(dequant).all():
            raise RuntimeError("Packed alltoall quant: dequantized tensor has inf/NaN")

        if _DEBUG and dist.is_initialized() and dist.get_rank() == 0:
            print(
                f"[PACKED-AT][recv] step={getattr(self, '_pq_step', '?')} "
                f"combined_numel={self._pq_combined.numel()} scale={scale.item():.6f} "
                f"dq_range=({float(dequant.min()):.4f},{float(dequant.max()):.4f})",
                flush=True,
            )

        return dequant.contiguous().view(self._pq_shape)

    def bound_exchange(self, curr_buffer):
        return patched_exchange_buffers(self, curr_buffer)

    def bound_next(self):
        return patched_next_buffer(self)

    _AllToAllRotater.exchange_buffers = bound_exchange
    _AllToAllRotater.next_buffer = bound_next
    _AllToAllRotater._patched_for_packed_quant = True

    if _DEBUG and dist.is_initialized() and dist.get_rank() == 0:
        print("[PACKED-AT] Patched _AllToAllRotater with single-op packed quantization", flush=True)


def unpatch_alltoall_packed_quant() -> None:
    """Restore original _AllToAllRotater methods."""
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    orig_ex = _PACKED_ORIGINAL_FUNCTIONS.pop("_AllToAllRotater_exchange_buffers_orig_packed", None)
    orig_nb = _PACKED_ORIGINAL_FUNCTIONS.pop("_AllToAllRotater_next_buffer_orig_packed", None)
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb
    try:
        delattr(_AllToAllRotater, "_patched_for_packed_quant")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Convenience entry point
# ---------------------------------------------------------------------------

def setup_packed_quant(rotate: str):
    """
    Configure packed quantization for the given CP rotation method.

    Args:
        rotate: "allgather" or "alltoall"

    Returns:
        PackedAllGatherQuantTransform for "allgather" (use with apply_transform + kv_phase).
        None for "alltoall" (_AllToAllRotater is patched in-place; no context manager needed).
    """
    if rotate == "allgather":
        return make_packed_allgather_transform()
    elif rotate == "alltoall":
        patch_alltoall_packed_quant()
        return None
    else:
        raise ValueError(f"Unknown rotate method: {rotate!r}. Expected 'allgather' or 'alltoall'.")


__all__ = [
    "PackedAllGatherQuantTransform",
    "make_packed_allgather_transform",
    "patch_alltoall_packed_quant",
    "unpatch_alltoall_packed_quant",
    "setup_packed_quant",
]
