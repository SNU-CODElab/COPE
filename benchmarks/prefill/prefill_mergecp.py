#!/usr/bin/env python3
"""Measure Merge-cp prefill latency with GPU-based adjacent KV pairing."""
import time, argparse, sys, os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.cuda.nvtx as nvtx

THIS_DIR = Path(__file__).resolve().parent
COPE_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(COPE_ROOT))

# GQA patch must be applied before any CP/torch.distributed imports below.
from prefill_gqa_patch import apply_gqa_context_parallel_patch

apply_gqa_context_parallel_patch()

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoModelForCausalLM, AutoTokenizer

from cope.methods import mergecp as merge_mod
from cope.utils import fc as fcwrap
from ttft_utils import rotate_kv_cache_from_cp_to_tp

fcwrap.enable_comm_patch()


def run_prefill(
    seq_len,
    batch,
    model,
    device,
    cp_mesh,
    sdpa_backend,
    merge_transform,
    warmup_count: int = 3,
    tokenizer=None,
    rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    rank = dist.get_rank()
    world = dist.get_world_size()
    cp_size = world

    def _pad_to_cp_requirement(input_ids, position_ids):
        B, T = input_ids.size()
        rem = T % (cp_size * 2)
        if rem != 0:
            pad_left = (cp_size * 2) - rem
            pad_id = 0
            if tokenizer is not None:
                pad_id = (
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else (tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
                )
            pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
            pad_pos = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)
            position_ids = position_ids + pad_left
            input_ids = torch.cat([pad_ids, input_ids], dim=1).contiguous()
            position_ids = torch.cat([pad_pos, position_ids], dim=1).contiguous()
            if rank == 0:
                print(f"Padded: {T} -> {T + pad_left} tokens")
        return input_ids, position_ids

    def _make_decode_inputs(input_ids, position_ids):
        return input_ids[:, -1:].contiguous(), position_ids[:, -1:].contiguous() + 1

    if warmup_count > 0:
        input_ids_w = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        position_ids_w = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
        input_ids_w, position_ids_w = _pad_to_cp_requirement(input_ids_w, position_ids_w)
        with torch.no_grad():
            for i in range(warmup_count):
                with sdpa_kernel(sdpa_backend):
                    with context_parallel(cp_mesh, buffers=(input_ids_w, position_ids_w), buffer_seq_dims=(1, 1)):
                        _ = model(input_ids_w, position_ids=position_ids_w, use_cache=True)
                dist.barrier()
                if rank == 0:
                    print(f"Warmup {i+1}/{warmup_count} done")

    dist.barrier()

    input_ids = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    input_ids, position_ids = _pad_to_cp_requirement(input_ids, position_ids)

    if rank == 0:
        print(f"Starting timed prefill: seq_len={seq_len}, batch={batch}")

    nvtx.range_push("TTFT_E2E")
    ttft_start = time.perf_counter()

    nvtx.range_push("PREFILL_E2E")
    prefill_start = time.perf_counter()

    with torch.no_grad():
        with sdpa_kernel(sdpa_backend):
            with context_parallel(cp_mesh, buffers=(input_ids, position_ids), buffer_seq_dims=(1, 1)):
                nvtx.range_push("PREFILL_FWD")
                outputs = model(input_ids, position_ids=position_ids, use_cache=True)
                nvtx.range_pop()

    prefill_end = time.perf_counter()
    nvtx.range_pop()

    if prefill_only:
        dist.barrier()
        ttft_end = time.perf_counter()
        nvtx.range_pop()
        prefill_ms = (prefill_end - prefill_start) * 1000
        if rank == 0:
            print(f"Prefill: {prefill_ms:.2f} ms")
        return prefill_ms, prefill_ms, 0.0

    merge_transform.suspend_for_decode()
    try:
        rotated_past = rotate_kv_cache_from_cp_to_tp(
            outputs.past_key_values, cp_mesh, method=rotate_method, seq_len=input_ids.size(1)
        )
        decode_input_ids, decode_position_ids = _make_decode_inputs(input_ids, position_ids)

        decode_start = time.perf_counter()
        with torch.no_grad():
            with sdpa_kernel(sdpa_backend):
                nvtx.range_push("DECODE_FWD")
                _ = model(
                    decode_input_ids,
                    position_ids=decode_position_ids,
                    past_key_values=rotated_past,
                    use_cache=True,
                )
                nvtx.range_pop()
        decode_end = time.perf_counter()
    finally:
        merge_transform.ensure_active()

    dist.barrier()
    ttft_end = time.perf_counter()
    nvtx.range_pop()

    prefill_ms = (prefill_end - prefill_start) * 1000
    decode_ms = (decode_end - decode_start) * 1000
    ttft_ms = (ttft_end - ttft_start) * 1000

    if rank == 0:
        print(f"Prefill: {prefill_ms:.2f} ms  Decode: {decode_ms:.2f} ms  TTFT: {ttft_ms:.2f} ms")

    return prefill_ms, ttft_ms, decode_ms


def parse_args():
    p = argparse.ArgumentParser()
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--compression_ratio", type=float, default=0.5,
                   help="Fraction of mergeable tokens to merge away (0.3 = drop 30%%, keep 70%%)")
    p.add_argument("--n_sink", type=int, default=16)
    p.add_argument("--lag_size", type=int, default=128)
    lb_group = p.add_mutually_exclusive_group()
    lb_group.add_argument("--load_balance", dest="load_balance", action="store_true")
    lb_group.add_argument("--no-load_balance", dest="load_balance", action="store_false")
    p.set_defaults(load_balance=True)
    p.add_argument("--rotate", type=str, default="allgather", choices=["allgather", "alltoall"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--prefill_only", action="store_true", default=default_prefill_only)
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)

    set_rotate_method(args.rotate)

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]

    if rank == 0:
        print("=" * 70)
        print("KV MERGE PREFILL LATENCY TEST — ALL-GPU (GQA-patched)")
        print("=" * 70)
        print(f"Model          : {args.repo}")
        print(f"Seq len        : {args.seq_len}")
        print(f"CP size        : {world}")
        print(f"Compression    : {args.compression_ratio:.2f}  (n_sink={args.n_sink} lag={args.lag_size})")
        print(f"Load balance   : {'ON' if args.load_balance else 'OFF'}")
        print(f"Rotate method  : {args.rotate}")
        print(f"Warmup         : {args.warmup}")
        print(f"Prefill only   : {'ON' if args.prefill_only else 'OFF'}")
        print("=" * 70)

    if rank == 0:
        print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.repo, torch_dtype=dtype, device_map=None,
    ).to(device).eval()

    tokenizer_kwargs = {"trust_remote_code": True}
    if "Yarn-Llama" in args.repo:
        tokenizer_kwargs["use_fast"] = False
    tokenizer = AutoTokenizer.from_pretrained(args.repo, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    merge_transform = merge_mod.make_kv_merge_allgpu_transform(
        compression_ratio=args.compression_ratio,
        n_sink=args.n_sink,
        lag_size=args.lag_size,
        preserve_load_balance_chunks=True,
    )
    merge_transform.setup()

    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance
    sdpa_backend = SDPBackend.FLASH_ATTENTION

    try:
        prefill_ms, ttft_ms, decode_ms = run_prefill(
            args.seq_len, args.batch, model, device, cp_mesh, sdpa_backend,
            merge_transform, args.warmup, tokenizer, args.rotate, args.prefill_only,
        )

        if rank == 0 and args.output:
            import json
            result = {
                "method": "merge_kv_allgpu",
                "model": args.repo,
                "seq_len": args.seq_len,
                "batch": args.batch,
                "cp_size": world,
                "compression_ratio": args.compression_ratio,
                "n_sink": args.n_sink,
                "lag_size": args.lag_size,
                "prefill_latency_ms": prefill_ms,
                "decode_latency_ms": decode_ms,
                "ttft_ms": ttft_ms,
                "rotate_method": args.rotate,
                "load_balance": args.load_balance,
                "prefill_only": args.prefill_only,
            }
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"Results saved to {args.output}")
    finally:
        merge_transform.cleanup()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
