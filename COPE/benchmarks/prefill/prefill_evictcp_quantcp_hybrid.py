#!/usr/bin/env python3
"""Measure Evict-cp+Q prefill latency with token selection followed by quantization."""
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
from transformers import AutoModelForCausalLM

from cope.methods.hybrid import PressQuantHybridTransform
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
    transform,
    warmup_count: int = 3,
    rotate_method: str = "allgather",
    prefill_only: bool = False,
):
    rank = dist.get_rank()
    cp_size = cp_mesh.mesh.shape[0]

    def _pad(input_ids, position_ids):
        B, T = input_ids.size()
        rem = T % (cp_size * 2)
        if rem != 0:
            pad = (cp_size * 2) - rem
            input_ids = torch.cat(
                [torch.zeros(B, pad, dtype=input_ids.dtype, device=device), input_ids], dim=1
            ).contiguous()
            position_ids = torch.cat(
                [torch.zeros(B, pad, dtype=position_ids.dtype, device=device),
                 position_ids + pad], dim=1
            ).contiguous()
        return input_ids, position_ids

    def _decode_inputs(input_ids, position_ids):
        return input_ids[:, -1:].contiguous(), (position_ids[:, -1:] + 1).contiguous()

    for i in range(warmup_count):
        iw = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
        pw = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
        iw, pw = _pad(iw, pw)
        with torch.no_grad():
            with sdpa_kernel(sdpa_backend):
                with context_parallel(cp_mesh, buffers=(iw, pw), buffer_seq_dims=(1, 1)):
                    _ = model(iw, position_ids=pw, use_cache=True)
        dist.barrier()
        if rank == 0:
            print(f"Warmup {i+1}/{warmup_count} completed")

    dist.barrier()
    input_ids = torch.randint(8, 16, (batch, seq_len), device=device, dtype=torch.long)
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
    input_ids, position_ids = _pad(input_ids, position_ids)

    if rank == 0:
        print(f"Starting timed prefill: seq_len={input_ids.size(1)}, batch={batch}")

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
            print(f"Prefill completed in {prefill_ms:.2f} ms")
            print("Prefill-only mode: skipped CP->TP rotation and decode")
        return prefill_ms, prefill_ms, 0.0

    transform.suspend_for_decode()

    rotated_past = rotate_kv_cache_from_cp_to_tp(
        outputs.past_key_values, cp_mesh, method=rotate_method,
        seq_len=input_ids.size(1),
    )
    dec_in, dec_pos = _decode_inputs(input_ids, position_ids)

    decode_start = time.perf_counter()
    with torch.no_grad():
        with sdpa_kernel(sdpa_backend):
            nvtx.range_push("DECODE_FWD")
            _ = model(dec_in, position_ids=dec_pos,
                      past_key_values=rotated_past, use_cache=True)
            nvtx.range_pop()
    decode_end = time.perf_counter()

    dist.barrier()
    ttft_end = time.perf_counter()
    nvtx.range_pop()

    prefill_ms = (prefill_end - prefill_start) * 1000
    decode_ms = (decode_end - decode_start) * 1000
    ttft_ms = (ttft_end - ttft_start) * 1000

    if rank == 0:
        print(f"Prefill completed in {prefill_ms:.2f} ms")
        print(f"First token (decode) in {decode_ms:.2f} ms")
        print(f"TTFT (prefill+first token) {ttft_ms:.2f} ms")

    return prefill_ms, ttft_ms, decode_ms


def parse_args():
    p = argparse.ArgumentParser(description="Measure Evict-cp+Q prefill latency with token selection followed by quantization.")
    default_prefill_only = os.environ.get("PREFILL_ONLY", "0") == "1"
    p.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seq_len", type=int, required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--scorer", default="lagkv", choices=["lagkv"])
    p.add_argument("--compression_ratio", type=float, default=0.5,
                   help="Fraction of KV tokens to drop per ring step (default 0.5 = keep 50%%)")
    p.add_argument("--quant_bits", type=int, default=8, choices=[2, 4, 8],
                   help="Quantization bit-width: 8, 4, or 2")
    p.add_argument("--quant_scaling", default="local", choices=["global", "local"],
                   help="INT8 scaling mode (ignored for INT4/INT2 which always use local)")
    p.add_argument("--group_size", type=int, default=0,
                   help="Per-group quantization group size for INT4/INT2 (0 = use default: 16 for INT4, 8 for INT2)")
    # LagKVPress options
    p.add_argument("--lagkv_n_sink", type=int, default=16,
                   help="[LagKV] Number of initial sink tokens to always keep")
    p.add_argument("--lagkv_lag_size", type=int, default=128,
                   help="[LagKV] Partition size for lag-relative scoring")
    lb_group = p.add_mutually_exclusive_group()
    lb_group.add_argument("--load_balance", dest="load_balance", action="store_true")
    lb_group.add_argument("--no-load_balance", dest="load_balance", action="store_false")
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

    # Resolve group size default
    gs = args.group_size
    if gs == 0:
        gs = {4: 16, 2: 8}.get(args.quant_bits, 0)

    if rank == 0:
        print("=" * 80)
        label = args.scorer.upper()
        print(f"{label}PRESS + INT{args.quant_bits} HYBRID CP PREFILL LATENCY TEST (GQA-patched)")
        print("=" * 80)
        print(f"Model             : {args.repo}")
        print(f"Seq length        : {args.seq_len}")
        print(f"Batch size        : {args.batch}")
        print(f"CP size           : {world}")
        print(f"Scorer            : {args.scorer}")
        print(f"Compression ratio : {args.compression_ratio:.3f}  (keep {100*(1-args.compression_ratio):.0f}%)")
        print(f"Quant bits        : INT{args.quant_bits}")
        if args.quant_bits == 8:
            print(f"Quant scaling     : {args.quant_scaling}")
        else:
            print(f"Group size        : {gs}")
        if args.scorer == "lagkv":
            print(f"  n_sink          : {args.lagkv_n_sink}")
            print(f"  lag_size        : {args.lagkv_lag_size}")
        print(f"Load balance      : {'ON' if args.load_balance else 'OFF'}")
        print(f"Rotate method     : {args.rotate}")
        print(f"Warmup            : {args.warmup}")
        print(f"Prefill only      : {'ON' if args.prefill_only else 'OFF'}")
        print("=" * 80)

    if rank == 0:
        print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.repo, torch_dtype=dtype, device_map=None
    ).to(device).eval()

    preserve_lb = args.load_balance

    # Build scorer-specific kwargs
    press_kwargs = {}
    if args.scorer == "lagkv":
        press_kwargs = dict(
            lagkv_n_sink=args.lagkv_n_sink,
            lagkv_lag_size=args.lagkv_lag_size,
        )

    transform = PressQuantHybridTransform(
        press_scorer=args.scorer,
        compression_ratio=args.compression_ratio,
        quant_bits=args.quant_bits,
        quant_scaling=args.quant_scaling,
        group_size=gs,
        preserve_lb_chunks=preserve_lb,
        **press_kwargs,
    )
    transform.setup()

    cp_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
    _cp_options.enable_load_balance = args.load_balance

    sdpa_backend = SDPBackend.FLASH_ATTENTION

    prefill_ms, ttft_ms, decode_ms = run_prefill(
        args.seq_len, args.batch, model, device, cp_mesh, sdpa_backend,
        transform, args.warmup, args.rotate, args.prefill_only,
    )

    transform.cleanup()

    if rank == 0 and args.output:
        import json
        result = {
            "method": f"press_quant_hybrid",
            "scorer": args.scorer,
            "quant_bits": args.quant_bits,
            "quant_scaling": args.quant_scaling,
            "group_size": gs,
            "model": args.repo,
            "compression_ratio": args.compression_ratio,
            "seq_len": args.seq_len,
            "batch": args.batch,
            "cp_size": world,
            "prefill_latency_ms": prefill_ms,
            "decode_latency_ms": decode_ms,
            "ttft_ms": ttft_ms,
            "rotate_method": args.rotate,
            "load_balance": args.load_balance,
            "prefill_only": args.prefill_only,
        }
        if args.scorer == "lagkv":
            result.update({
                "lagkv_n_sink": args.lagkv_n_sink,
                "lagkv_lag_size": args.lagkv_lag_size,
            })
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {args.output}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
