#!/usr/bin/env python3
"""Measure Quant-cp prefill latency with packed INT8 KV shards and local scales."""

import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
PREFILL_ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(PREFILL_ROOT))

# GQA patch must be applied before any model/CP imports
from prefill_gqa_patch import apply_gqa_context_parallel_patch

apply_gqa_context_parallel_patch()

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
import torch.cuda.nvtx as nvtx

from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.experimental import context_parallel
from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoModelForCausalLM, AutoTokenizer

COPE_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(COPE_ROOT))

from cope.utils import comm_metrics as cm
from cope.utils import fc as fcwrap
from cope.utils.comm_transform import apply_transform, NullTransform
from cope.methods import quantcp as qc

fcwrap.enable_comm_patch()


def run_prefill(
    seq_len,
    batch,
    model,
    device,
    cp_mesh,
    sdpa_backend,
    quant_transform,
    warmup_count: int = 3,
    tokenizer=None,
    rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    rank = dist.get_rank()
    world = dist.get_world_size()
    cp_size = world

    def _pad(input_ids, position_ids):
        B, T = input_ids.size()
        rem = T % (cp_size * 2)
        if rem != 0:
            pad_left = (cp_size * 2) - rem
            pad_id = 0
            if tokenizer is not None:
                pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
            pad_ids = torch.full((B, pad_left), pad_id, dtype=input_ids.dtype, device=device)
            pad_pos = torch.zeros((B, pad_left), dtype=position_ids.dtype, device=device)
            position_ids = position_ids + pad_left
            input_ids = torch.cat([pad_ids, input_ids], dim=1).contiguous()
            position_ids = torch.cat([pad_pos, position_ids], dim=1).contiguous()
            if rank == 0:
                print(f"Padded: {T} -> {T + pad_left} tokens")
        return input_ids, position_ids

    def _fwd(input_ids, position_ids):
        with sdpa_kernel(sdpa_backend):
            with context_parallel(cp_mesh, buffers=(input_ids, position_ids), buffer_seq_dims=(1, 1)):
                nvtx.range_push("QUANT_SCOPE")
                with apply_transform(quant_transform):
                    nvtx.range_push("PREFILL_FWD")
                    with cm.kv_phase():
                        out = model(input_ids, position_ids=position_ids, use_cache=True)
                    nvtx.range_pop()
                nvtx.range_pop()
        return out

    # Warmup
    if warmup_count > 0:
        ids_w = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        pos_w = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
        ids_w, pos_w = _pad(ids_w, pos_w)
        with torch.no_grad():
            for i in range(warmup_count):
                _fwd(ids_w, pos_w)
                dist.barrier()
                if rank == 0:
                    print(f"Warmup {i+1}/{warmup_count} done")

    # Timed run
    dist.barrier()
    input_ids = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    input_ids, position_ids = _pad(input_ids, position_ids)

    if rank == 0:
        print(f"Timed prefill: seq_len={seq_len}, batch={batch}")

    nvtx.range_push("TTFT_E2E")
    nvtx.range_push("PREFILL_E2E")
    prefill_start = time.perf_counter()
    ttft_start = prefill_start

    with torch.no_grad():
        _fwd(input_ids, position_ids)

    prefill_end = time.perf_counter()
    nvtx.range_pop()

    dist.barrier()
    ttft_end = time.perf_counter()
    nvtx.range_pop()

    prefill_ms = (prefill_end - prefill_start) * 1000
    ttft_ms = (ttft_end - ttft_start) * 1000

    if rank == 0:
        print(f"Prefill: {prefill_ms:.2f} ms")

    return prefill_ms, ttft_ms, 0.0


def parse_args():
    p = argparse.ArgumentParser()
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True)
    p.add_argument("--batch", type=int, default=1)
    lb = p.add_mutually_exclusive_group()
    lb.add_argument("--load_balance", dest="load_balance", action="store_true")
    lb.add_argument("--no-load_balance", dest="load_balance", action="store_false")
    p.set_defaults(load_balance=True)
    p.add_argument("--rotate", default="allgather", choices=["allgather", "alltoall"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--prefill_only", action="store_true", default=default_prefill_only)
    p.add_argument("--output", default=None)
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
        print("PACKED QUANT PREFILL TEST (GQA-patched)")
        print("=" * 70)
        print(f"Model    : {args.repo}")
        print(f"Seq len  : {args.seq_len}  Batch: {args.batch}  CP: {world}")
        print(f"Rotate   : {args.rotate}  LB: {args.load_balance}")
        print(f"Warmup   : {args.warmup}")
        print("=" * 70)

    model = AutoModelForCausalLM.from_pretrained(
        args.repo, torch_dtype=dtype, device_map=None
    ).to(device).eval()

    tokenizer_kwargs = {"trust_remote_code": True}
    if "Yarn-Llama" in args.repo:
        tokenizer_kwargs["use_fast"] = False
    tokenizer = AutoTokenizer.from_pretrained(args.repo, **tokenizer_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    # Set up packed quantization
    if args.rotate == "allgather":
        quant_transform = qc.make_packed_allgather_transform()
        if rank == 0:
            print("✓ PackedAllGatherQuantTransform: single all_gather_tensor per layer")
    else:  # alltoall
        qc.patch_alltoall_packed_quant()
        quant_transform = NullTransform()  # rotater handles quant; CommTransform is no-op
        if rank == 0:
            print("✓ patch_alltoall_packed_quant: single permute_tensor per ring step")

    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance

    prefill_ms, ttft_ms, decode_ms = run_prefill(
        args.seq_len, args.batch, model, device, cp_mesh,
        SDPBackend.FLASH_ATTENTION, quant_transform,
        args.warmup, tokenizer, args.rotate, args.prefill_only,
    )

    # Unpatch alltoall if needed
    if args.rotate == "alltoall":
        qc.unpatch_alltoall_packed_quant()

    if rank == 0 and args.output:
        result = {
            "method": "quant_packed",
            "model": args.repo,
            "scaling_mode": "local_packed",
            "seq_len": args.seq_len,
            "batch": args.batch,
            "cp_size": world,
            "prefill_latency_ms": prefill_ms,
            "decode_latency_ms": decode_ms,
            "ttft_ms": ttft_ms,
            "rotate_method": args.rotate,
            "load_balance": args.load_balance,
            "prefill_only": args.prefill_only,
            "note": "Each collective carries both the quantized KV data and its scale.",
        }
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved: {args.output}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
