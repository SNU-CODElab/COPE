"""Merge-cp selects disjoint adjacent KV pairs on the GPU.

For an even window with full matching, only the even tiling covers every
token. Otherwise, select the highest-scoring pairs in each parity and use
the tiling with the larger sum of cosine similarities. Each segment merges
the same number of pairs to keep ring payloads uniform. Protected tokens
and load-balancing boundaries are preserved."""

import os
import time
from typing import Optional

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from cope.utils.comm_transform import CommTransform


_MERGE_KV_CONFIG: dict = {
    "compression_ratio": 0.5,
    "n_sink": 16,
    "lag_size": 128,
    "preserve_load_balance_chunks": True,
}

_MERGE_KV_ENABLED = False
_ORIGINAL_RING_ATTENTION = None
_CALL_COUNT = 0
_ACTIVE_CALL_ID: Optional[int] = None


def _log_enabled() -> bool:
    return os.environ.get("LOG_KV_MERGE", "0") == "1"


def _rank0() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def _log(msg: str) -> None:
    if not _log_enabled():
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    print(f"[KV-MERGE-ALLGPU][r{rank}] {msg}", flush=True)


def _assert_uniform_send_shape(pg, payload: torch.Tensor, call_id: int) -> None:
    """Debug guard: fixed-shape ring collectives require uniform payloads."""
    if os.environ.get("MERGE_KV_ASSERT", "0") != "1":
        return
    if pg is None or dist.get_world_size(pg) <= 1:
        return

    gathered = [torch.zeros_like(payload) for _ in range(dist.get_world_size(pg))]
    dist.all_gather(gathered, payload, group=pg)
    rows = [tuple(int(x) for x in item.cpu().tolist()) for item in gathered]
    if len(set(rows)) != 1:
        raise RuntimeError(
            "merge_kv produced non-uniform ring payloads on CP ranks "
            f"(call_id={call_id}, rows=(total_numel,k_seq,v_seq)={rows})"
        )


def _resolve_pg(group):
    if group is None:
        return None
    if isinstance(group, DeviceMesh):
        return group.get_group()
    return group


def _maybe_expand_kv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    if q.dim() < 2 or k.dim() < 2:
        return k, v
    n_q, n_kv = q.size(1), k.size(1)
    if n_q == n_kv or n_kv <= 0 or n_q % n_kv != 0:
        return k, v
    r = n_q // n_kv
    return k.repeat_interleave(r, dim=1), v.repeat_interleave(r, dim=1)


def apply_kv_merge(
    k: torch.Tensor,
    v: torch.Tensor,
    compression_ratio: float,
    n_sink: int,
    lag_size: int,
    preserve_lb: bool,
    rank: int = 0,
    size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge the local KV shard before sending in the CP ring (all-GPU selection).

    Interface identical to merge_kv.apply_kv_merge; only the pair-selection
    mechanism inside _apply_kv_merge_segment differs.
    """
    if preserve_lb and k.size(2) % 2 == 0:
        half_len = k.size(2) // 2
        base_n_merge = _compute_n_merge(half_len, n_sink, lag_size, compression_ratio,
                                        preserve_even=True)
        sink1 = n_sink if rank == 0 else 0
        lag2 = lag_size if rank == 0 else 0
        k1, k2 = k.chunk(2, dim=2)
        v1, v2 = v.chunk(2, dim=2)
        k1_out, v1_out = _apply_kv_merge_segment(
            k1, v1, compression_ratio, sink1, 0, preserve_even=True,
            n_merge_override=base_n_merge,
        )
        k2_out, v2_out = _apply_kv_merge_segment(
            k2, v2, compression_ratio, 0, lag2, preserve_even=True,
            n_merge_override=base_n_merge,
        )
        return torch.cat([k1_out, k2_out], dim=2), torch.cat([v1_out, v2_out], dim=2)

    base_n_merge = _compute_n_merge(k.size(2), n_sink, lag_size, compression_ratio,
                                    preserve_even=preserve_lb)
    sink = n_sink if rank == 0 else 0
    lag = lag_size if rank == (size - 1) else 0
    return _apply_kv_merge_segment(
        k, v, compression_ratio, sink, lag, preserve_even=preserve_lb,
        n_merge_override=base_n_merge,
    )


def _compute_n_merge(
    seq_len: int,
    n_sink: int,
    lag_size: int,
    compression_ratio: float,
    preserve_even: bool,
) -> int:
    """Uniform n_merge for all CP ranks. Identical to merge_kv_fast."""
    eligible_min = max(0, seq_len - max(n_sink, lag_size))
    max_pairs = eligible_min // 2
    if max_pairs == 0 or compression_ratio <= 0.0:
        return 0
    n = int(round(seq_len * compression_ratio))
    n = min(n, max_pairs)
    if preserve_even and (seq_len - n) % 2 != 0:
        if n + 1 <= max_pairs:
            n += 1
        elif n > 0:
            n -= 1
    return n


def _gpu_parity_topk_select(
    sim_1d: torch.Tensor,
    key_norms: torch.Tensor,
    n_merge: int,
    merge_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fully-vectorized GPU pair selection (no host round-trip).

    Pick n_merge highest-similarity disjoint adjacent pairs from the even tiling
    OR the odd tiling, whichever tiling has the higher summed similarity. Both
    tilings are non-overlapping by construction. Role assignment (anchor vs
    neighbor) is the higher-key-norm endpoint, matching the greedy variant.

    The even/odd decision uses a scalar `torch.where` on GPU tensors, so the
    whole routine stays on-device — no `.cpu()`, no Python selection loop.
    """
    device = sim_1d.device
    even_starts = torch.arange(0, merge_len - 1, 2, device=device, dtype=torch.long)
    odd_starts = torch.arange(1, merge_len - 1, 2, device=device, dtype=torch.long)

    have_even = even_starts.numel() >= n_merge  # shape-only, no sync
    have_odd = odd_starts.numel() >= n_merge

    even_sel = even_score = None
    odd_sel = odd_score = None
    if have_even:
        es = sim_1d[even_starts]
        et = torch.topk(es, n_merge).indices
        even_sel = even_starts[et]
        even_score = es[et].sum()
    if have_odd:
        os_ = sim_1d[odd_starts]
        ot = torch.topk(os_, n_merge).indices
        odd_sel = odd_starts[ot]
        odd_score = os_[ot].sum()

    if even_sel is None and odd_sel is None:
        raise RuntimeError(
            f"merge_kv_allgpu could not construct {n_merge} disjoint pairs "
            f"from merge_len={merge_len}"
        )
    if odd_sel is None:
        starts = even_sel
    elif even_sel is None:
        starts = odd_sel
    else:
        # Both parities viable: pick the higher-scoring one on-device (no sync).
        use_even = (even_score >= odd_score)  # 0-dim bool GPU tensor
        starts = torch.where(use_even, even_sel, odd_sel)

    ends = starts + 1
    a_ge_b = key_norms[starts] >= key_norms[ends]
    anchors = torch.where(a_ge_b, starts, ends)
    neighbors = torch.where(a_ge_b, ends, starts)
    return anchors, neighbors


def _apply_kv_merge_segment(
    k: torch.Tensor,
    v: torch.Tensor,
    compression_ratio: float,
    n_sink: int,
    lag_size: int,
    preserve_even: bool,
    n_merge_override: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge one contiguous CP segment — selection stays entirely on the GPU."""
    _, _, seq_len, _ = k.shape

    merge_start = n_sink
    merge_end = seq_len - lag_size
    merge_len = merge_end - merge_start

    if merge_len < 2 or compression_ratio <= 0.0:
        return k, v

    if n_merge_override is not None:
        n_merge = n_merge_override
    else:
        n_merge = int(round(merge_len * compression_ratio))
    max_pairs = merge_len // 2
    n_merge = min(n_merge, max_pairs)

    if n_merge_override is None and preserve_even and (seq_len - n_merge) % 2 != 0:
        if n_merge + 1 <= max_pairs:
            n_merge += 1
        elif n_merge > 0:
            n_merge -= 1

    if n_merge <= 0:
        return k, v

    forced_full_matching = (n_merge == max_pairs and merge_len % 2 == 0)

    k_mid = k[:, :, merge_start:merge_end, :]
    v_mid = v[:, :, merge_start:merge_end, :]

    k_l = F.normalize(k_mid[:, :, :-1, :].float(), dim=-1, eps=1e-8)
    k_r = F.normalize(k_mid[:, :, 1:, :].float(), dim=-1, eps=1e-8)
    sim_1d = (k_l * k_r).sum(dim=-1).mean(dim=1).mean(dim=0)

    key_norms = k_mid.float().norm(dim=-1).mean(dim=(0, 1))
    key_norms_ph = k_mid.float().norm(dim=-1).mean(dim=0)

    if forced_full_matching:
        idx_a = torch.arange(0, merge_len - 1, 2, device=k.device, dtype=torch.long)
        idx_b = idx_a + 1
        a_ge_b = key_norms[idx_a] >= key_norms[idx_b]
        anchors = torch.where(a_ge_b, idx_a, idx_b)
        neighbors = torch.where(a_ge_b, idx_b, idx_a)
        _log(
            f"forced_full_matching merge_len={merge_len} n_merge={n_merge}; "
            f"even tiling on GPU (bit-identical to fast)"
        )
    else:
        # General case: vectorized parity-topk selection — no host round-trip.
        anchors, neighbors = _gpu_parity_topk_select(sim_1d, key_norms, n_merge, merge_len)
        _log(
            f"gpu_parity_topk merge_len={merge_len} n_merge={n_merge}; "
            f"selection stayed on device (no .cpu(), no python loop)"
        )

    if anchors.numel() != n_merge:
        raise RuntimeError(
            f"merge_kv_allgpu selected {anchors.numel()} pairs, expected {n_merge}; "
            f"merge_len={merge_len}"
        )
    if anchors.numel() == 0:
        return k, v

    # Asymmetric V blend — identical arithmetic to merge_kv_fast.
    v_mid_adj = v_mid.clone()
    w_anchor = key_norms_ph[:, anchors].to(device=k.device, dtype=torch.float32).clamp_min(1e-6)
    w_neighbor = key_norms_ph[:, neighbors].to(device=k.device, dtype=torch.float32).clamp_min(1e-6)
    n_selected = anchors.numel()
    denom = (w_anchor + w_neighbor).view(1, -1, n_selected, 1)
    weighted_avg = (
        v_mid[:, :, anchors, :].float() * w_anchor.view(1, -1, n_selected, 1)
        + v_mid[:, :, neighbors, :].float() * w_neighbor.view(1, -1, n_selected, 1)
    ) / denom

    pair_idx = torch.minimum(anchors, neighbors)
    pair_sim = sim_1d[pair_idx].to(device=k.device, dtype=torch.float32)
    blend = ((pair_sim - 0.5) / 0.5).clamp(0.0, 1.0).view(1, 1, -1, 1)
    v_anchor = v_mid[:, :, anchors, :].float()
    v_mid_adj[:, :, anchors, :] = (v_anchor + blend * (weighted_avg - v_anchor)).to(v.dtype)

    is_neighbor = torch.zeros(merge_len, dtype=torch.bool, device=k.device)
    is_neighbor[neighbors] = True
    keep = (~is_neighbor).nonzero(as_tuple=True)[0]

    k_mid_out = k_mid[:, :, keep, :]
    v_mid_out = v_mid_adj[:, :, keep, :]

    k_out = torch.cat([k[:, :, :merge_start, :], k_mid_out, k[:, :, merge_end:, :]], dim=2)
    v_out = torch.cat([v[:, :, :merge_start, :], v_mid_out, v[:, :, merge_end:, :]], dim=2)

    _log(
        f"seq {seq_len}->{k_out.size(2)} "
        f"sink={n_sink} lag={lag_size} merged={anchors.numel()}/{merge_len}"
    )
    return k_out, v_out


def enable_kv_merge(
    compression_ratio: float = 0.5,
    n_sink: int = 16,
    lag_size: int = 128,
    preserve_load_balance_chunks: bool = True,
) -> None:
    global _MERGE_KV_ENABLED
    _MERGE_KV_CONFIG.update({
        "compression_ratio": float(compression_ratio),
        "n_sink": int(n_sink),
        "lag_size": int(lag_size),
        "preserve_load_balance_chunks": bool(preserve_load_balance_chunks),
    })
    _MERGE_KV_ENABLED = True
    if _rank0():
        print(
            f"[KV-MERGE-ALLGPU] Enabled: cr={compression_ratio:.4f} "
            f"n_sink={n_sink} lag={lag_size} preserve_lb={preserve_load_balance_chunks}",
            flush=True,
        )


def disable_kv_merge() -> None:
    global _MERGE_KV_ENABLED
    _MERGE_KV_ENABLED = False
    if _rank0():
        print("[KV-MERGE-ALLGPU] Disabled", flush=True)


def _patch_ring_attention_for_kv_merge() -> None:
    global _ORIGINAL_RING_ATTENTION
    import torch.distributed.tensor.experimental._attention as att_mod
    from torch.distributed.tensor.experimental._attention import (
        _CausalBehavior,
        _SDPAMerger,
        _cp_options,
        _create_rotater,
        _is_causal_behavior,
    )

    if _ORIGINAL_RING_ATTENTION is None:
        _ORIGINAL_RING_ATTENTION = att_mod._templated_ring_attention

    def _patched_ring_attention(
        group, seq_dim, op, query, key, value, is_causal=False, **kwargs
    ):
        global _ACTIVE_CALL_ID, _CALL_COUNT
        if not _MERGE_KV_ENABLED:
            return _ORIGINAL_RING_ATTENTION(
                group, seq_dim, op, query, key, value, is_causal, **kwargs
            )

        cfg = _MERGE_KV_CONFIG
        pg = _resolve_pg(group)
        assert isinstance(pg, dist.ProcessGroup), "process group must be single dimension"
        rank = dist.get_rank(pg)
        size = dist.get_world_size(pg)

        key = key.contiguous()
        value = value.contiguous()

        preserve_lb = cfg["preserve_load_balance_chunks"] and _cp_options.enable_load_balance

        _ACTIVE_CALL_ID = _CALL_COUNT
        try:
            call_id = _ACTIVE_CALL_ID
            t0 = time.perf_counter()
            _log(
                f"ring_enter call_id={call_id} rotate={_cp_options.rotate_method} "
                f"lb={_cp_options.enable_load_balance} q={tuple(query.shape)} "
                f"k={tuple(key.shape)} v={tuple(value.shape)}"
            )

            send_k, send_v = apply_kv_merge(
                key,
                value,
                compression_ratio=cfg["compression_ratio"],
                n_sink=cfg["n_sink"],
                lag_size=cfg["lag_size"],
                preserve_lb=preserve_lb,
                rank=rank,
                size=size,
            )

            send_k_numel = send_k.numel()
            send_k_shape = tuple(send_k.shape)
            send_v_shape = tuple(send_v.shape)
            total_send_numel = send_k_numel + send_v.numel()
            _log(
                f"ring_merged call_id={call_id} send_k={send_k_shape} "
                f"send_v={send_v_shape} send_numel={total_send_numel} "
                f"merge_ms={(time.perf_counter() - t0) * 1000:.2f}"
            )
            payload = torch.tensor(
                [total_send_numel, send_k.size(seq_dim), send_v.size(seq_dim)],
                device=key.device,
                dtype=torch.long,
            )
            _assert_uniform_send_shape(pg, payload, call_id)

            if _log_enabled():
                t_sync = time.perf_counter()
                torch.cuda.synchronize()
                _log(
                    f"ring_synced call_id={call_id} "
                    f"sync_ms={(time.perf_counter() - t_sync) * 1000:.2f}"
                )

            sdpa_merger = _SDPAMerger(_cp_options.convert_to_f32, seq_dim=seq_dim)
            rotater = _create_rotater(pg, 2)
            rest = []

            for i in range(size):
                if i > 0:
                    _log(f"ring_recv_wait call_id={call_id} iter={i}")
                    recv = rotater.next_buffer()
                    _log(
                        f"ring_recv_done call_id={call_id} iter={i} "
                        f"recv_numel={recv.numel()}"
                    )
                    curr_k = recv[:send_k_numel].reshape(send_k_shape)
                    curr_v = recv[send_k_numel:].reshape(send_v_shape)
                else:
                    curr_k = key
                    curr_v = value

                if i < size - 1:
                    buf = (
                        torch.cat([send_k.flatten(), send_v.flatten()])
                        if i == 0
                        else torch.cat([curr_k.flatten(), curr_v.flatten()])
                    )
                    _log(
                        f"ring_send call_id={call_id} iter={i} "
                        f"send_numel={buf.numel()}"
                    )
                    rotater.exchange_buffers(buf)

                cb = _is_causal_behavior(rank=rank, world_size=size, i=i, is_causal=is_causal)
                if cb == _CausalBehavior.SKIP:
                    continue

                if i == 0 or not (_cp_options.enable_load_balance and is_causal):
                    q, k_, v_, partial = query, curr_k, curr_v, False
                elif i <= rank:
                    q = query
                    k_ = curr_k.chunk(2, dim=seq_dim)[0]
                    v_ = curr_v.chunk(2, dim=seq_dim)[0]
                    partial = False
                else:
                    q = query.chunk(2, dim=seq_dim)[1]
                    k_, v_, partial = curr_k, curr_v, True

                k_attn, v_attn = _maybe_expand_kv(q, k_, v_)
                _log(
                    f"ring_attn call_id={call_id} iter={i} partial={partial} "
                    f"q={tuple(q.shape)} k={tuple(k_attn.shape)} "
                    f"v={tuple(v_attn.shape)} causal={cb.value}"
                )
                out, lse, *rest = op(q, k_attn, v_attn, is_causal=cb.value, **kwargs)
                sdpa_merger.step(out, lse, partial)

            return *sdpa_merger.results(), *rest
        finally:
            _ACTIVE_CALL_ID = None
            _CALL_COUNT += 1

    att_mod._templated_ring_attention = _patched_ring_attention


def _restore_ring_attention_for_kv_merge() -> None:
    global _ORIGINAL_RING_ATTENTION
    if _ORIGINAL_RING_ATTENTION is None:
        return
    import torch.distributed.tensor.experimental._attention as att_mod
    att_mod._templated_ring_attention = _ORIGINAL_RING_ATTENTION
    _ORIGINAL_RING_ATTENTION = None


class MergeKVAllGPUTransform(CommTransform):
    def __init__(
        self,
        compression_ratio: float = 0.5,
        n_sink: int = 16,
        lag_size: int = 128,
        preserve_load_balance_chunks: bool = True,
    ):
        self.compression_ratio = compression_ratio
        self.n_sink = n_sink
        self.lag_size = lag_size
        self.preserve_load_balance_chunks = preserve_load_balance_chunks
        self._active = False

    def setup(self) -> None:
        enable_kv_merge(
            compression_ratio=self.compression_ratio,
            n_sink=self.n_sink,
            lag_size=self.lag_size,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_kv_merge()
        self._active = True
        if _rank0():
            print("✓ KV merge (all-GPU) ready", flush=True)

    def cleanup(self) -> None:
        disable_kv_merge()
        _restore_ring_attention_for_kv_merge()
        self._active = False

    def ensure_active(self) -> None:
        if self._active:
            return
        enable_kv_merge(
            compression_ratio=self.compression_ratio,
            n_sink=self.n_sink,
            lag_size=self.lag_size,
            preserve_load_balance_chunks=self.preserve_load_balance_chunks,
        )
        _patch_ring_attention_for_kv_merge()
        self._active = True

    def suspend_for_decode(self) -> None:
        if not self._active:
            return
        disable_kv_merge()
        _restore_ring_attention_for_kv_merge()
        self._active = False

    def pre(self, op_name: str, args, kwargs, scope: dict):
        return args, kwargs, None

    def post(self, op_name: str, out, token, scope: dict):
        return out


def make_kv_merge_allgpu_transform(
    compression_ratio: float = 0.5,
    n_sink: int = 16,
    lag_size: int = 128,
    preserve_load_balance_chunks: bool = True,
) -> MergeKVAllGPUTransform:
    return MergeKVAllGPUTransform(
        compression_ratio=compression_ratio,
        n_sink=n_sink,
        lag_size=lag_size,
        preserve_load_balance_chunks=preserve_load_balance_chunks,
    )
