# Evict-cp uses LagKV scores to prune remote KV payloads.
# Local causal attention retains the full KV shard.
# Supports both allgather and alltoall rotate methods.
# With preserve_load_balance_chunks=True, pruning is applied independently to each
# half-chunk so that chunk(2, dim=2) in the load-balance branches remains valid.

import os
from typing import Callable

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as fc
from torch.distributed.device_mesh import DeviceMesh

from cope.utils.comm_transform import CommTransform


def _maybe_expand_kv_heads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand KV heads to match Q heads for GQA, if needed."""
    if q.dim() < 2 or k.dim() < 2:
        return k, v
    q_heads = q.size(1)
    kv_heads = k.size(1)
    if q_heads == kv_heads:
        return k, v
    if kv_heads <= 0 or q_heads % kv_heads != 0:
        return k, v  # let op fail with a clear error
    repeat_factor = q_heads // kv_heads
    k_exp = k.repeat_interleave(repeat_factor, dim=1)
    v_exp = v.repeat_interleave(repeat_factor, dim=1)
    return k_exp, v_exp


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_PRESS_CONFIG: dict = {
    "compression_ratio": 0.5,
    "preserve_load_balance_chunks": True,
    "lagkv_n_sink": 4,
    "lagkv_lag_size": 128,
}

_PRESS_ENABLED = False
_ORIGINAL_RING_ATTENTION = None
_ORIGINAL_ALLTOALL_FUNCTIONS: dict = {}
_PRESS_RING_ATTENTION_CALL_COUNT = 0
_PRESS_ACTIVE_CALL_ID = None

# PRESS_LOCAL_MODE controls local attention at ring step zero.
# full (default) preserves causal attention over the complete local shard.
# pruned_noncausal is for timing only. Queries can attend to future tokens.
# pruned_masked restores causality using the retained tokens' original indices.
_VALID_LOCAL_MODES = ("full", "pruned_noncausal", "pruned_masked")


def _local_mode() -> str:
    mode = os.environ.get("PRESS_LOCAL_MODE", "full").strip().lower()
    if mode not in _VALID_LOCAL_MODES:
        raise ValueError(
            f"PRESS_LOCAL_MODE={mode!r} invalid; expected one of {_VALID_LOCAL_MODES}"
        )
    return mode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _press_log_enabled() -> bool:
    return os.environ.get("LONGBENCH_LOG_KV_PRESS", "0") == "1"


def _rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _resolve_process_group(group):
    if group is None:
        return None
    if isinstance(group, DeviceMesh):
        return group.get_group()
    return group


def _press_log(msg: str) -> None:
    if not _press_log_enabled():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    print(f"[KV-PRESS][r{rank}] {msg}", flush=True)


def _format_tensor_shape(x: torch.Tensor) -> str:
    return str(tuple(int(v) for v in x.shape))


def _get_current_layer_id() -> int:
    if _PRESS_ACTIVE_CALL_ID is not None:
        return int(_PRESS_ACTIVE_CALL_ID)
    return int(_PRESS_RING_ATTENTION_CALL_COUNT)


# ---------------------------------------------------------------------------
# LagKV scoring
# Takes (key, value) of shape [B, H, T, D] and returns scores [B, H, T].
# Higher score = more important = kept.
# ---------------------------------------------------------------------------

def _lagkv_partition_score(target_v: torch.Tensor) -> torch.Tensor:
    """
    Lag-relative score for each partition except the last.

    target_v : [B, H, num_partitions, lag_size, D]
    Returns  : [B, H, num_partitions-1, lag_size]

    Each partition p is scored by how much its tokens deviate from the
    min/max range of partition p+1 (the "lag reference").  Scores are
    softmax-normalised within each partition so they lie in (0, 1).
    """
    ref = target_v[:, :, 1:]    # [B, H, P-1, lag_size, D]
    v   = target_v[:, :, :-1]   # [B, H, P-1, lag_size, D]

    min_r = ref.min(dim=-2).values.unsqueeze(-2).expand_as(v)
    max_r = ref.max(dim=-2).values.unsqueeze(-2).expand_as(v)

    denom = (max_r - min_r).clamp_min(1e-12)
    score = ((v - min_r) / denom).std(dim=-1)  # [B, H, P-1, lag_size]
    return score.softmax(dim=-1)


def _lagkv_scores(
    key: torch.Tensor,
    value: torch.Tensor,
    n_sink: int = 4,
    lag_size: int = 128,
    **_,
) -> torch.Tensor:
    """
    LagKVPress: lag-relative information-based KV scoring for CP ring attention.

    Tokens in the compressible region are grouped into partitions of ``lag_size``.
    Each partition p is scored using partition p+1 as a reference (lag-relative
    information).  The last partition in the segmented region has no reference, so
    it is treated as part of the always-kept tail together with any remainder
    tokens beyond ``end_idx``.

    n_sink initial tokens are always protected (score = 1.0).
    If the local shard is shorter than ``n_sink + 2 * lag_size`` no compression
    is applied — consistent with the original LagKVPress behaviour and safe for
    CP half-chunk scoring under ``preserve_load_balance_chunks``.

    Higher score = more important = kept (compatible with topk selection in
    ``_select_segment``).
    """
    bsz, num_kv_heads, q_len, d = key.shape

    if lag_size <= 0:
        raise ValueError(f"lag_size must be positive, got {lag_size}")
    if n_sink < 0:
        raise ValueError(f"n_sink must be non-negative, got {n_sink}")

    if q_len < n_sink + 2 * lag_size:
        # Shard too short — no compression; rank sliding part so topk works.
        score = torch.ones((bsz, num_kv_heads, q_len), dtype=key.dtype, device=key.device)
        if q_len > n_sink:
            score[:, :, n_sink:] = (
                torch.arange(q_len - n_sink, device=key.device) / (q_len - n_sink)
            ).to(key.dtype)
        _press_log(
            f"lagkv_short_shard q_len={q_len} threshold={n_sink + 2 * lag_size} "
            f"n_sink={n_sink} lag_size={lag_size} "
            f"shape={_format_tensor_shape(key)} no_compression=yes"
        )
        return score

    end_idx = n_sink + ((q_len - n_sink) // lag_size) * lag_size
    # tail_len covers the last reference partition + any remainder past end_idx
    tail_len = lag_size + q_len - end_idx
    num_partitions = (end_idx - n_sink) // lag_size

    # ---- score compressible region [n_sink : end_idx] ----
    # reshape to [B, H, num_partitions, lag_size, D]
    key_parts = key[:, :, n_sink:end_idx].view(bsz, num_kv_heads, -1, lag_size, d)
    val_parts = value[:, :, n_sink:end_idx].view(bsz, num_kv_heads, -1, lag_size, d)

    key_score = _lagkv_partition_score(key_parts)  # [B, H, P-1, lag_size]
    val_score = _lagkv_partition_score(val_parts)
    score = (key_score + val_score) / 2            # [B, H, P-1, lag_size]

    # Rank-normalise within each partition → values in [0, 1)
    score = score.argsort(dim=-1).argsort(dim=-1) / lag_size
    score = score.to(key.dtype)

    # ---- assemble full score vector ----
    sink_score = torch.ones((bsz, num_kv_heads, n_sink), dtype=key.dtype, device=key.device)
    tail_score = torch.ones((bsz, num_kv_heads, tail_len), dtype=key.dtype, device=key.device)
    full_score = torch.cat([sink_score, score.reshape(bsz, num_kv_heads, -1), tail_score], dim=-1)
    if _press_log_enabled():
        mid_tokens = max(0, q_len - n_sink - tail_len)
        protected = n_sink + tail_len
        score_min = float(full_score.min().item()) if full_score.numel() > 0 else float("nan")
        score_mean = float(full_score.mean().item()) if full_score.numel() > 0 else float("nan")
        score_max = float(full_score.max().item()) if full_score.numel() > 0 else float("nan")
        _press_log(
            f"lagkv_score q_len={q_len} n_sink={n_sink} lag_size={lag_size} "
            f"partitions={num_partitions} protected={protected} mid_tokens={mid_tokens} "
            f"tail_len={tail_len} score[min={score_min:.6f},mean={score_mean:.6f},max={score_max:.6f}]"
        )
    return full_score


# ---------------------------------------------------------------------------
# Selection core
# ---------------------------------------------------------------------------

def _select_segment(
    k_seg: torch.Tensor,
    v_seg: torch.Tensor,
    n_keep: int,
    scorer_fn: Callable,
    scorer_kwargs: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Keep n_keep tokens from a segment [B, H, seg_len, D] by score.
    Tokens are sorted back to their original position order after selection.
    Returns (k_kept, v_kept, kept_idx) where kept_idx is [B, H, n_keep]
    (indices within the segment, ascending).
    """
    n_keep = min(n_keep, k_seg.size(2))
    scores = scorer_fn(k_seg, v_seg, **scorer_kwargs)  # [B, H, seg_len]
    idx = scores.topk(n_keep, dim=-1).indices           # [B, H, n_keep]
    idx, _ = idx.sort(dim=-1)                           # restore original order
    idx_kv = idx.unsqueeze(-1).expand(-1, -1, -1, k_seg.size(-1))
    if _press_log_enabled():
        score_min = float(scores.min().item()) if scores.numel() > 0 else float("nan")
        score_max = float(scores.max().item()) if scores.numel() > 0 else float("nan")
        score_mean = float(scores.mean().item()) if scores.numel() > 0 else float("nan")
        first_sel = int(idx[..., 0].min().item()) if idx.numel() > 0 else -1
        last_sel = int(idx[..., -1].max().item()) if idx.numel() > 0 else -1
        _press_log(
            f"segment_select seg_shape={_format_tensor_shape(k_seg)} "
            f"n_keep={n_keep} score[min={score_min:.6f},mean={score_mean:.6f},max={score_max:.6f}] "
            f"sel_range=[{first_sel},{last_sel}]"
        )
    return (
        k_seg.gather(2, idx_kv).contiguous(),
        v_seg.gather(2, idx_kv).contiguous(),
        idx,
    )


def select_kv_by_scoring(
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    seq_dim: int,
    compression_ratio: float,
    scorer_fn: Callable,
    scorer_kwargs: dict,
    preserve_load_balance_chunks: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Prune KV tokens using a scoring function, keeping (1 - compression_ratio) fraction.

    With preserve_load_balance_chunks=True the sequence is split into two equal halves
    and selection is applied independently to each half, preserving the two-chunk layout
    that PyTorch CP's chunk(2, dim=2) load-balance logic relies on.

    Returns (pruned_key, pruned_value, meta).
    """
    if key.shape != value.shape:
        raise ValueError(
            f"Key/value shape mismatch: {tuple(key.shape)} vs {tuple(value.shape)}"
        )

    seq_len = int(key.size(seq_dim))
    n_keep_total = max(1, int(seq_len * (1 - compression_ratio)))
    if scorer_kwargs.get("lag_size") is not None:
        n_sink = int(scorer_kwargs.get("n_sink", 0))
        lag_size = int(scorer_kwargs["lag_size"])
        protected_min = seq_len if seq_len < n_sink + 2 * lag_size else (n_sink + lag_size + (seq_len - (n_sink + ((seq_len - n_sink) // lag_size) * lag_size)))
        if n_keep_total < protected_min:
            _press_log(
                f"lagkv_keep_warning seq_len={seq_len} n_keep={n_keep_total} "
                f"protected_min={protected_min} n_sink={n_sink} lag_size={lag_size} "
                f"compression_ratio={compression_ratio:.4f}"
            )

    # Work with seq in dim=2
    k = key.movedim(seq_dim, 2).contiguous()
    v = value.movedim(seq_dim, 2).contiguous()

    if preserve_load_balance_chunks and seq_len % 2 == 0:
        half = seq_len // 2
        # Equal keep counts preserve the two load-balanced chunks.
        n_keep_first = n_keep_second = max(1, int(half * (1 - compression_ratio)))

        k1, v1, idx1 = _select_segment(k[:, :, :half], v[:, :, :half], n_keep_first, scorer_fn, scorer_kwargs)
        k2, v2, idx2 = _select_segment(k[:, :, half:], v[:, :, half:], n_keep_second, scorer_fn, scorer_kwargs)
        sel_k = torch.cat([k1, k2], dim=2)
        sel_v = torch.cat([v1, v2], dim=2)
        # Kept indices in the local shard's concatenated coordinate system
        # (second half offset by `half`). Valid for causal comparison because
        # the load-balance pairing puts the early global chunk entirely before
        # the late one within the local concat.
        kept_idx = torch.cat([idx1, idx2 + half], dim=-1)
        segment_keeps = [n_keep_first, n_keep_second]
    else:
        sel_k, sel_v, kept_idx = _select_segment(k, v, n_keep_total, scorer_fn, scorer_kwargs)
        segment_keeps = [n_keep_total]

    sel_key = sel_k.movedim(2, seq_dim).contiguous()
    sel_value = sel_v.movedim(2, seq_dim).contiguous()

    meta = {
        "input_tokens": seq_len,
        "output_tokens": int(sel_key.size(seq_dim)),
        "compression_ratio": compression_ratio,
        "segment_keeps": segment_keeps,
        # [B, H_kv, n_keep_total] indices into the local shard (seq positions
        # in the shard's concatenated coordinate system), ascending per half.
        "kept_indices": kept_idx,
    }
    _press_log(
        f"select_kv scorer={scorer_fn.__name__} "
        f"input={seq_len} output={meta['output_tokens']} keeps={segment_keeps} "
        f"key={_format_tensor_shape(key)} -> {_format_tensor_shape(sel_key)} "
        f"value={_format_tensor_shape(value)} -> {_format_tensor_shape(sel_value)}"
    )
    return sel_key, sel_value, meta


# ---------------------------------------------------------------------------
# Causally-exact local attention over pruned KV (PRESS_LOCAL_MODE=pruned_masked)
# ---------------------------------------------------------------------------

def _masked_local_attention(
    query: torch.Tensor,
    key_pruned: torch.Tensor,
    value_pruned: torch.Tensor,
    kept_idx: torch.Tensor,
    q_chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact causal attention of the full local query block over a PRUNED local
    KV set, honoring the kept tokens' original positions in the shard.

    query        : [B, H_q, S_q, D]
    key_pruned   : [B, H_kv, S_kv, D]  (kept tokens, original order)
    value_pruned : [B, H_kv, S_kv, D]
    kept_idx     : [B, H_kv, S_kv]  original local indices of kept tokens

    Mask rule: query at local index t may attend kept token j iff
    kept_idx[j] <= t. Local indices are causally consistent under the
    load-balance concat (early chunk strictly precedes late chunk globally).

    Returns (out [B, H_q, S_q, D] in query dtype, lse [B, H_q, S_q] float32),
    matching the (out, logsumexp) contract of the ring SDPA op so the result
    can be fed to _SDPAMerger. Computed in float32, chunked over query rows to
    bound the materialized score matrix.

    Use this path for accuracy checks. Its latency includes explicit masking
    and cannot be compared directly with FlashAttention.
    """
    bsz, h_q, s_q, d = query.shape
    h_kv = key_pruned.size(1)
    if h_q != h_kv:
        if h_kv <= 0 or h_q % h_kv != 0:
            raise ValueError(f"GQA head mismatch: H_q={h_q}, H_kv={h_kv}")
        rep = h_q // h_kv
        key_pruned = key_pruned.repeat_interleave(rep, dim=1)
        value_pruned = value_pruned.repeat_interleave(rep, dim=1)
        kept_idx = kept_idx.repeat_interleave(rep, dim=1)

    scale = d ** -0.5
    q32 = query.float()
    k32 = key_pruned.float()
    v32 = value_pruned.float()
    # [B, H, 1, S_kv] broadcastable against per-chunk query positions
    kept = kept_idx.unsqueeze(2)

    outs, lses = [], []
    for start in range(0, s_q, q_chunk):
        stop = min(start + q_chunk, s_q)
        q_pos = torch.arange(start, stop, device=query.device).view(1, 1, -1, 1)
        scores = torch.matmul(q32[:, :, start:stop], k32.transpose(-1, -2)) * scale
        scores = scores.masked_fill(kept > q_pos, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)              # [B, H, chunk]
        attn = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(attn, v32))
        lses.append(lse)

    out = torch.cat(outs, dim=2).to(query.dtype)
    lse = torch.cat(lses, dim=2).float()
    return out, lse


# ---------------------------------------------------------------------------
# AllToAll rotater patch (handles variable-size pruned KV buffers)
# ---------------------------------------------------------------------------

def _patch_alltoall_rotater_for_press():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    if "_AllToAllRotater_exchange_buffers_press" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_exchange_buffers_press"] = (
            _AllToAllRotater.exchange_buffers
        )
    if "_AllToAllRotater_next_buffer_press" not in _ORIGINAL_ALLTOALL_FUNCTIONS:
        _ORIGINAL_ALLTOALL_FUNCTIONS["_AllToAllRotater_next_buffer_press"] = (
            _AllToAllRotater.next_buffer
        )

    def patched_exchange_buffers(self, curr_buffer: torch.Tensor) -> None:
        if not _PRESS_ENABLED:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_exchange_buffers_press"
            ](self, curr_buffer)

        current_layer = _get_current_layer_id()
        if getattr(self, "_press_layer", None) != current_layer:
            self._press_layer = current_layer
            self._press_step = 0
            self._press_flat_buf = None

        step = getattr(self, "_press_step", 0)
        size = dist.get_world_size(self._pg)
        dsts = list(range(1, size)) + [0]

        if step == 0:
            # First call: send what was passed (pruned KV from local rank)
            send_flat = curr_buffer.contiguous().view(-1)
        else:
            # Subsequent calls: forward the buffer received from the previous rank.
            # _press_flat_buf is updated by patched_next_buffer to the received buffer.
            send_flat = getattr(self, "_press_flat_buf", None)
            if send_flat is None:
                send_flat = curr_buffer.contiguous().view(-1)

        self._buffer = fc.permute_tensor(send_flat, dsts, self._pg)
        self._press_flat_buf = send_flat
        self._press_step = step + 1
        _press_log(
            f"alltoall_send layer={current_layer} step={step} send_numel={send_flat.numel()}"
        )

    def patched_next_buffer(self) -> torch.Tensor:
        current_layer = _get_current_layer_id()
        if getattr(self, "_press_layer", None) != current_layer:
            return _ORIGINAL_ALLTOALL_FUNCTIONS[
                "_AllToAllRotater_next_buffer_press"
            ](self)

        assert self._buffer is not None
        recv = self._buffer.wait() if hasattr(self._buffer, "wait") else self._buffer
        # Update so exchange_buffers at the next step forwards this received buffer.
        self._press_flat_buf = recv.contiguous()
        _press_log(
            f"alltoall_next layer={current_layer} recv_numel={recv.numel()}"
        )
        return self._press_flat_buf

    _AllToAllRotater.exchange_buffers = patched_exchange_buffers
    _AllToAllRotater.next_buffer = patched_next_buffer


def _restore_alltoall_rotater_for_press():
    try:
        from torch.distributed.tensor.experimental._attention import _AllToAllRotater
    except ImportError:
        return

    orig_ex = _ORIGINAL_ALLTOALL_FUNCTIONS.pop(
        "_AllToAllRotater_exchange_buffers_press", None
    )
    orig_nb = _ORIGINAL_ALLTOALL_FUNCTIONS.pop(
        "_AllToAllRotater_next_buffer_press", None
    )
    if orig_ex is not None:
        _AllToAllRotater.exchange_buffers = orig_ex
    if orig_nb is not None:
        _AllToAllRotater.next_buffer = orig_nb


# ---------------------------------------------------------------------------
# Ring attention patch
# ---------------------------------------------------------------------------

def _build_scorer() -> tuple[Callable, dict]:
    """Build (scorer_fn, scorer_kwargs) from current _PRESS_CONFIG. LagKV only."""
    return _lagkv_scores, {
        "n_sink": int(_PRESS_CONFIG["lagkv_n_sink"]),
        "lag_size": int(_PRESS_CONFIG["lagkv_lag_size"]),
    }


def _patch_ring_attention_for_press():
    global _ORIGINAL_RING_ATTENTION, _PRESS_ACTIVE_CALL_ID, _PRESS_RING_ATTENTION_CALL_COUNT
    import torch.distributed.tensor.experimental._attention as attention_module
    from torch.distributed.tensor.experimental._attention import (
        _CausalBehavior,
        _SDPAMerger,
        _cp_options,
        _create_rotater,
        _is_causal_behavior,
    )

    if _ORIGINAL_RING_ATTENTION is None:
        _ORIGINAL_RING_ATTENTION = attention_module._templated_ring_attention

    def patched_ring_attention(group, seq_dim, op, query, key, value, is_causal=False, **kwargs):
        global _PRESS_ACTIVE_CALL_ID, _PRESS_RING_ATTENTION_CALL_COUNT

        if not _PRESS_ENABLED:
            return _ORIGINAL_RING_ATTENTION(
                group, seq_dim, op, query, key, value, is_causal, **kwargs
            )

        if is_causal and (query.size(2) != key.size(2)):
            raise NotImplementedError(
                "is_causal requires the same query and context sequence lengths"
            )
        if not is_causal and _cp_options.enable_load_balance:
            raise RuntimeError("Load balancing requires `is_causal=True`.")

        pg = _resolve_process_group(group)
        assert isinstance(pg, dist.ProcessGroup), "process group must be single dimension"
        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)

        key = key.contiguous()
        value = value.contiguous()

        preserve_lb = (
            bool(_PRESS_CONFIG["preserve_load_balance_chunks"])
            and bool(_cp_options.enable_load_balance)
        )
        scorer_fn, scorer_kwargs = _build_scorer()
        local_mode = _local_mode()

        call_id = _PRESS_RING_ATTENTION_CALL_COUNT
        _PRESS_ACTIVE_CALL_ID = call_id
        try:
            _press_log(
                f"ring_enter call_id={call_id} scorer=lagkv "
                f"local_mode={local_mode} "
                f"ratio={_PRESS_CONFIG['compression_ratio']} "
                f"rotate={_cp_options.rotate_method} lb={_cp_options.enable_load_balance} "
                f"q={tuple(query.shape)} k={tuple(key.shape)} v={tuple(value.shape)} "
                f"q_heads={query.size(1) if query.dim() > 1 else -1} "
                f"kv_heads={key.size(1) if key.dim() > 1 else -1}"
            )

            # --- Prune local KV for communication (not for local compute) ---
            send_key, send_value, meta = select_kv_by_scoring(
                key,
                value,
                seq_dim=seq_dim,
                compression_ratio=float(_PRESS_CONFIG["compression_ratio"]),
                scorer_fn=scorer_fn,
                scorer_kwargs=scorer_kwargs,
                preserve_load_balance_chunks=preserve_lb,
            )
            send_key_numel = send_key.numel()
            send_key_shape = tuple(send_key.shape)
            send_value_shape = tuple(send_value.shape)
            kept_idx = meta["kept_indices"]

            _press_log(
                f"ring_pruned call_id={call_id} "
                f"send_k={send_key_shape} send_v={send_value_shape} "
                f"send_numel={send_key.numel() + send_value.numel()} "
                f"keeps={meta['segment_keeps']}"
            )

            # Flush all pending GPU ops from scoring/selection before NCCL.
            # Without this, async CUDA ops from topk/gather may still be in-flight
            # on the compute stream when the NCCL all_gather allocates its output
            # buffer, which can lead to illegal memory access errors.
            torch.cuda.synchronize()

            sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=seq_dim)
            rotater = _create_rotater(pg, 2)
            rest = []

            for i in range(size):
                # ---- Receive remote KV (steps i>0) ----
                if i > 0:
                    next_kv = rotater.next_buffer()
                    _press_log(
                        f"ring_recv call_id={call_id} iter={i} recv_numel={next_kv.numel()}"
                    )
                    curr_key = next_kv[:send_key_numel].reshape(send_key_shape)
                    curr_value = next_kv[send_key_numel:].reshape(send_value_shape)
                else:
                    # i=0: use FULL local KV so is_causal=True works correctly.
                    # The bottom-right causal mask with halved KV would zero out
                    # the first seq_len//2 queries and freeze their LSE at +inf,
                    # making all subsequent SDPAMerger updates ineffective.
                    curr_key = key
                    curr_value = value

                # ---- Send KV into the ring ----
                if i < (size - 1):
                    # At i=0: send pruned KV (communication reduction).
                    # At i>0: forward the received pruned KV to the next rank.
                    kv_to_send = (
                        torch.cat([send_key.flatten(), send_value.flatten()])
                        if i == 0
                        else torch.cat([curr_key.flatten(), curr_value.flatten()])
                    )
                    _press_log(
                        f"ring_send call_id={call_id} iter={i} send_numel={kv_to_send.numel()} "
                        f"local_full={'yes' if i == 0 else 'no'}"
                    )
                    rotater.exchange_buffers(kv_to_send)

                # Optional local attention over the pruned shard.
                # In the pruned local modes, the local attention at i=0 uses the
                # SAME pruned KV that is transmitted, instead of the full local
                # shard. Transmitted payload is identical to mode "full", so the
                # arms differ only in what local attention sees.
                if i == 0 and local_mode != "full":
                    if local_mode == "pruned_masked":
                        # Causally exact over pruned KV (math attention + LSE).
                        assert seq_dim == 2, "pruned_masked assumes [B,H,S,D] layout"
                        out, logsumexp = _masked_local_attention(
                            query, send_key, send_value, kept_idx
                        )
                        _press_log(
                            f"ring_attn call_id={call_id} iter=0 naive=masked "
                            f"q={tuple(query.shape)} k={send_key_shape}"
                        )
                        sdpa_merger.step(out, logsumexp, False)
                    else:  # pruned_noncausal
                        k_attn, v_attn = _maybe_expand_kv_heads(
                            query, send_key, send_value
                        )
                        _press_log(
                            f"ring_attn call_id={call_id} iter=0 naive=noncausal "
                            f"q={tuple(query.shape)} k={send_key_shape}"
                        )
                        out, logsumexp, *rest = op(
                            query, k_attn, v_attn, is_causal=False, **kwargs
                        )
                        sdpa_merger.step(out, logsumexp, False)
                    continue

                # ---- Determine causal behavior ----
                is_causal_behavior = _is_causal_behavior(
                    rank=rank, world_size=size, i=i, is_causal=is_causal
                )
                if is_causal_behavior == _CausalBehavior.SKIP:
                    _press_log(f"ring_skip call_id={call_id} iter={i}")
                    continue

                # ---- Select q, k, v for this SDPA call ----
                # At i=0: curr_key/curr_value are full local KV.
                # At i>0: curr_key/curr_value are pruned remote KV (seq_len//2 * (1-ratio)).
                # The load-balance chunk(2) branches are semantically correct:
                #   - i>0, i<=rank: take first half-chunk of remote pruned KV
                #   - i>0, i>rank:  take second half-chunk of local Q, use full remote pruned KV
                if i == 0 or (not _cp_options.enable_load_balance or not is_causal):
                    q, k, v, partial = query, curr_key, curr_value, False
                elif i <= rank:
                    q, k, v, partial = (
                        query,
                        curr_key.chunk(2, dim=2)[0],
                        curr_value.chunk(2, dim=2)[0],
                        False,
                    )
                else:
                    q, k, v, partial = query.chunk(2, dim=2)[1], curr_key, curr_value, True

                _press_log(
                    f"ring_attn call_id={call_id} iter={i} partial={partial} "
                    f"q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)} "
                    f"q_heads={q.size(1) if q.dim() > 1 else -1} "
                    f"kv_heads={k.size(1) if k.dim() > 1 else -1} "
                    f"causal={is_causal_behavior.value}"
                )

                k_attn, v_attn = _maybe_expand_kv_heads(q, k, v)
                if _press_log_enabled() and (k_attn.shape != k.shape or v_attn.shape != v.shape):
                    _press_log(
                        f"gqa_expand call_id={call_id} iter={i} "
                        f"k={tuple(k.shape)} -> {tuple(k_attn.shape)} "
                        f"v={tuple(v.shape)} -> {tuple(v_attn.shape)}"
                    )
                out, logsumexp, *rest = op(
                    q, k_attn, v_attn,
                    is_causal=is_causal_behavior.value,
                    **kwargs,
                )
                sdpa_merger.step(out, logsumexp, partial)

            return *sdpa_merger.results(), *rest
        finally:
            _PRESS_ACTIVE_CALL_ID = None
            _PRESS_RING_ATTENTION_CALL_COUNT += 1

    attention_module._templated_ring_attention = patched_ring_attention


def _restore_original_ring_attention():
    global _ORIGINAL_RING_ATTENTION
    if _ORIGINAL_RING_ATTENTION is None:
        return
    import torch.distributed.tensor.experimental._attention as attention_module
    attention_module._templated_ring_attention = _ORIGINAL_RING_ATTENTION


# ---------------------------------------------------------------------------
# Enable / disable for LagKVPress
# ---------------------------------------------------------------------------

def enable_lagkv_press(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
    n_sink: int = 4,
    lag_size: int = 128,
):
    """
    Enable LagKVPress CP ring eviction.

    Tokens are scored by their lag-relative information: each partition is
    evaluated against the next partition as a reference.  Sink tokens
    (``n_sink``) and the tail (last reference partition + remainder) are
    always kept.

    Parameters
    ----------
    compression_ratio : float
        Fraction of KV tokens to remove before ring communication.
    preserve_load_balance_chunks : bool
        Apply scoring independently to each half-chunk so PyTorch CP's
        ``chunk(2, dim=2)`` load-balance logic remains valid.
    n_sink : int
        Number of initial tokens always preserved (attention sinks).
    lag_size : int
        Partition size for lag-relative scoring.  Each CP shard must be
        at least ``n_sink + 2 * lag_size`` tokens for compression to
        trigger; shorter shards are left uncompressed.
    """
    global _PRESS_ENABLED
    _PRESS_CONFIG.update({
        "compression_ratio": float(compression_ratio),
        "preserve_load_balance_chunks": bool(preserve_load_balance_chunks),
        "lagkv_n_sink": int(n_sink),
        "lagkv_lag_size": int(lag_size),
    })
    _PRESS_ENABLED = True
    if _rank0():
        print(
            f"[KV-PRESS] LagKVPress enabled: "
            f"compression_ratio={compression_ratio:.4f}, "
            f"n_sink={n_sink}, lag_size={lag_size}, "
            f"preserve_lb_chunks={preserve_load_balance_chunks}",
            flush=True,
        )


def disable_lagkv_press():
    global _PRESS_ENABLED
    _PRESS_ENABLED = False
    if _rank0():
        print("[KV-PRESS] LagKVPress disabled", flush=True)


def press_enabled() -> bool:
    return _PRESS_ENABLED


# ---------------------------------------------------------------------------
# CommTransform wrapper (for hybrid / pipeline integration)
# ---------------------------------------------------------------------------

class LagKVPressTransform(CommTransform):
    """
    CommTransform adapter for LagKVPress CP ring eviction.

    Usage::

        t = LagKVPressTransform(compression_ratio=0.5, n_sink=4, lag_size=128)
        t.setup()
        # ... run model ...
        t.cleanup()
    """

    def __init__(
        self,
        compression_ratio: float = 0.5,
        preserve_load_balance_chunks: bool = True,
        n_sink: int = 4,
        lag_size: int = 128,
    ):
        self.compression_ratio = float(compression_ratio)
        self.preserve_load_balance_chunks = bool(preserve_load_balance_chunks)
        self.n_sink = int(n_sink)
        self.lag_size = int(lag_size)
        self._runtime_active = False

    def setup(self):
        enable_lagkv_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
            n_sink=self.n_sink,
            lag_size=self.lag_size,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True
        if _rank0():
            print("✓ LagKVPress CP ring eviction ready", flush=True)

    def cleanup(self):
        disable_lagkv_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def ensure_active(self):
        if self._runtime_active:
            return
        enable_lagkv_press(
            compression_ratio=self.compression_ratio,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
            n_sink=self.n_sink,
            lag_size=self.lag_size,
        )
        _patch_ring_attention_for_press()
        _patch_alltoall_rotater_for_press()
        self._runtime_active = True

    def suspend_for_decode(self):
        if not self._runtime_active:
            return
        disable_lagkv_press()
        _restore_original_ring_attention()
        _restore_alltoall_rotater_for_press()
        self._runtime_active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def make_lagkv_press_transform(
    compression_ratio: float = 0.5,
    preserve_load_balance_chunks: bool = True,
    n_sink: int = 4,
    lag_size: int = 128,
) -> LagKVPressTransform:
    return LagKVPressTransform(
        compression_ratio=compression_ratio,
        preserve_load_balance_chunks=preserve_load_balance_chunks,
        n_sink=n_sink,
        lag_size=lag_size,
    )
