#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

# Simple replacement for nemo's read_manifest - just reads JSONL files
def read_manifest(file_path):
    """Read JSONL manifest file (replacement for nemo.collections.asr.parts.utils.manifest_utils.read_manifest)."""
    data = []
    if os.path.exists(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    return data

COPE_ROOT = Path(os.environ.get("COPE_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(COPE_ROOT))

from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from cope.utils.cp_tp_inference import (  # noqa: E402
    DEFAULT_EVICT_ANCHOR_TOKENS,
    DEFAULT_EVICT_WINDOW_TOKENS,
    apply_model_tp,
    run_inference_with_optimization,
    set_context_parallel,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--data_file", type=Path, required=True)
    parser.add_argument("--save_file", type=Path, required=True)
    parser.add_argument("--tokens_to_generate", type=int, required=True)
    parser.add_argument("--cp_size", type=int, default=4)
    parser.add_argument("--tp_size", type=int, default=2)
    parser.add_argument(
        "--optimization",
        type=str,
        default="baseline",
        choices=[
            "baseline",
            "quant",
            "lagkv_press",
            "lagkv_int8_hybrid",
            "lagkv_int4_hybrid",
            "lagkv_int2_hybrid",
            "merge_kv_allgpu",
            "merge_quant_allgpu_hybrid",
        ],
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=None,
        help="Group size for INT4/INT2 quantisation in press+quant hybrid methods. "
             "Default: None → use per-bit-width KIVI defaults (INT4=16, INT2=8).",
    )
    parser.add_argument(
        "--v_group_size",
        type=int,
        default=32,
        help="V group size for KAA-V hybrid methods (32 or 64). K group size is always 16.",
    )
    parser.add_argument("--keep_ratio", type=float, default=0.7)
    parser.add_argument("--compression_ratio", type=float, default=0.5)
    parser.add_argument(
        "--num_sinks",
        type=int,
        default=128,
        help="CURPress sink count. For lagkv_press, this is legacy/backward-compatible only; prefer --lagkv_lag_size.",
    )
    parser.add_argument(
        "--lagkv_n_sink",
        type=int,
        default=4,
        help="LagKVPress: number of initial sink tokens always protected.",
    )
    parser.add_argument(
        "--lagkv_lag_size",
        type=int,
        default=None,
        help="LagKVPress: partition size used for lag-relative scoring.",
    )
    parser.add_argument(
        "--leverage_type",
        type=str,
        default="kv_product",
        choices=["key", "value", "kv_avg", "kv_product"],
    )
    parser.add_argument("--no_local_approx", action="store_true")
    parser.add_argument("--use_random_leverage", action="store_true")
    parser.add_argument(
        "--eviction_scope",
        type=str,
        default="pre_shard",
        choices=["pre_shard", "shard"],
        help="Eviction application scope: pre-shard (legacy) or shard (post-sharding per CP rank).",
    )
    parser.add_argument("--scaling_mode", type=str, default="local", choices=["global", "local"])
    parser.add_argument("--max_seq_length", type=int, default=32768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=32)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--subset", type=str, default="validation")
    parser.add_argument("--chunk_idx", type=int, default=0)
    parser.add_argument("--chunk_amount", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument(
        "--rotate_method",
        type=str,
        default="allgather",
        choices=["allgather", "alltoall"],
        help="CP KV rotation method (prefill only). Decode stays TP-only.",
    )
    # Query-aware scoring args
    parser.add_argument(
        "--qa_scorer",
        type=str,
        default="ea",
        choices=["ea", "quest"],
        help="QA scorer for ea_press/quest_press and hybrid *_qa_press methods.",
    )
    parser.add_argument(
        "--base_ratio",
        type=float,
        default=0.5,
        help="Blend weight of the base scorer for hybrid QA methods (knorm/cur/lagkv).",
    )
    parser.add_argument(
        "--quest_page_size",
        type=int,
        default=16,
        help="Page granularity for QUEST scorer (16 = original QUEST page size).",
    )
    # QAwarePress hyperparameters
    parser.add_argument(
        "--no_cross_rank_stats",
        action="store_true",
        help="Use local attention statistics without cross-rank aggregation.",
    )
    parser.add_argument(
        "--qaware_refresh_interval",
        type=int,
        default=1,
        help="qaware_press: all-reduce+broadcast every K layers (1=exact, 2=half NCCL calls).",
    )
    return parser.parse_args()


def broadcast_prompt(prompt):
    obj_list = [prompt]
    dist.broadcast_object_list(obj_list, src=0)
    return obj_list[0]


def load_manifest(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    return read_manifest(str(path))


def save_prediction(save_path, record):
    with open(save_path, "a", encoding="utf-8") as fout:
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")


def filter_chunk(data, chunk_idx, chunk_amount):
    if chunk_amount <= 1:
        return data
    return [sample for idx, sample in enumerate(data) if idx % chunk_amount == chunk_idx]


def setup_optimizations(args, model, rank):
    quant_transform = None
    recomp_transform = None
    merge_transform = None
    press_transform = None
    if args.optimization == "quant":
        if args.scaling_mode == "global":
            raise ValueError(
                "Global scaling is unsupported. Use --scaling_mode local."
            )
        if rank == 0:
            print("[SETUP] Using standalone quantization (quantcp, packed local scale)")
        from cope.methods import quantcp

        quant_transform = quantcp.make_packed_allgather_transform()

    elif args.optimization == "lagkv_press":
        from cope.methods import evictcp

        lagkv_lag_size = args.lagkv_lag_size if args.lagkv_lag_size is not None else args.num_sinks
        if rank == 0:
            print(
                "[SETUP] Enabling LagKVPress CP ring pruning "
                f"(compression_ratio={args.compression_ratio}, "
                f"n_sink={args.lagkv_n_sink}, lag_size={lagkv_lag_size}, "
                f"preserve_lb_chunks={_cp_options.enable_load_balance})"
            )
        press_transform = evictcp.make_lagkv_press_transform(
            compression_ratio=args.compression_ratio,
            preserve_load_balance_chunks=_cp_options.enable_load_balance,
            n_sink=args.lagkv_n_sink,
            lag_size=lagkv_lag_size,
        )
        press_transform.setup()

    elif args.optimization in {"lagkv_int8_hybrid", "lagkv_int4_hybrid", "lagkv_int2_hybrid"}:
        from cope.methods.evictcp_quantcp_hybrid import (
            make_lagkv_int8_hybrid, make_lagkv_int4_hybrid, make_lagkv_int2_hybrid,
        )
        _hybrid_factory_map = {
            "lagkv_int8_hybrid": make_lagkv_int8_hybrid,
            "lagkv_int4_hybrid": make_lagkv_int4_hybrid,
            "lagkv_int2_hybrid": make_lagkv_int2_hybrid,
        }
        _hfactory = _hybrid_factory_map[args.optimization]
        _bits = int(args.optimization.split("_int")[1].split("_")[0])  # 8 / 4 / 2
        lagkv_lag_size = args.lagkv_lag_size if args.lagkv_lag_size is not None else args.num_sinks
        _hkwargs = dict(
            compression_ratio=args.compression_ratio,
            preserve_lb_chunks=_cp_options.enable_load_balance,
            n_sink=args.lagkv_n_sink,
            lag_size=lagkv_lag_size,
        )
        if _bits == 8:
            _hkwargs["quant_scaling"] = args.scaling_mode
        elif args.group_size is not None:
            _hkwargs["group_size"] = args.group_size
        # else: omit group_size → factory uses per-bit-width KIVI defaults (INT4=16, INT2=8)
        if rank == 0:
            print(
                f"[SETUP] Enabling {args.optimization} "
                f"(compression_ratio={args.compression_ratio}, INT{_bits}, "
                + (f"scaling_mode={args.scaling_mode}" if _bits == 8
                   else f"group_size={args.group_size if args.group_size is not None else 'kivi-default'}")
                + f", preserve_lb_chunks={_cp_options.enable_load_balance})"
            )
        press_transform = _hfactory(**_hkwargs)
        press_transform.setup()

    elif args.optimization == "merge_kv_allgpu":
        from cope.methods import mergecp as merge_kv_allgpu_mod

        if rank == 0:
            print("[SETUP] Enabling on-device (all-GPU) cosine-similarity KV merge")
        lag_size = args.lagkv_lag_size if args.lagkv_lag_size is not None else 128
        merge_transform = merge_kv_allgpu_mod.make_kv_merge_allgpu_transform(
            compression_ratio=args.compression_ratio,
            n_sink=args.lagkv_n_sink,
            lag_size=lag_size,
            preserve_load_balance_chunks=_cp_options.enable_load_balance,
        )
        merge_transform.setup()

    elif args.optimization == "merge_quant_allgpu_hybrid":
        from cope.methods.mergecp_quantcp_hybrid import make_merge_quant_allgpu_hybrid

        lag_size = args.lagkv_lag_size if args.lagkv_lag_size is not None else 128
        if rank == 0:
            print(
                "[SETUP] Enabling MergeKV(all-GPU) + packed-INT8-quant hybrid "
                f"(compression_ratio={args.compression_ratio}, "
                f"n_sink={args.lagkv_n_sink}, lag_size={lag_size}, "
                f"preserve_lb_chunks={_cp_options.enable_load_balance})"
            )
        press_transform = make_merge_quant_allgpu_hybrid(
            compression_ratio=args.compression_ratio,
            n_sink=args.lagkv_n_sink,
            lag_size=lag_size,
            preserve_lb_chunks=_cp_options.enable_load_balance,
        )
        press_transform.setup()

    elif args.optimization == "baseline":
        if rank == 0:
            print("BASELINE mode - Manual TP decoding:")

    return quant_transform, recomp_transform, merge_transform, press_transform


def cleanup_optimizations(merge_transform, press_transform):
    try:
        if merge_transform is not None:
            merge_transform.cleanup()
    except Exception:
        pass
    try:
        if press_transform is not None:
            press_transform.cleanup()
    except Exception:
        pass


def main():
    args = parse_args()
    if os.environ.get("RULER_GQA_POSTCOMM", "0") == "1":
        from gqa_postcomm_patch import apply_gqa_postcomm_patch  # noqa: E402
        import torch.distributed.tensor.experimental as dt_exp  # noqa: E402

        apply_gqa_postcomm_patch()
        # Propagate the patched context_parallel into the shared inference module.
        set_context_parallel(dt_exp.context_parallel)

    # Match official RULER: temperature=0.0 means do_sample=False (greedy decoding)
    # Our manual decode loop uses LONGBENCH_FORCE_GREEDY to achieve the same behavior
    if args.temperature <= 0.0:
        os.environ.setdefault("LONGBENCH_FORCE_GREEDY", "1")  # Equivalent to do_sample=False
    else:
        os.environ.setdefault("LONGBENCH_FORCE_GREEDY", "0")  # Equivalent to do_sample=True

    # Initialize distributed
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == args.cp_size * args.tp_size, "WORLD_SIZE must equal cp_size * tp_size"
    if rank == 0 and os.environ.get("RULER_GQA_POSTCOMM", "0") == "1":
        print("[CP-TP] RULER_GQA_POSTCOMM=1: using post-communication GQA expansion patch")
    if rank == 0:
        print(
            f"[CP-TP] Args optimization={args.optimization} rotate_method={args.rotate_method} "
            f"cp={args.cp_size} tp={args.tp_size} compression_ratio={args.compression_ratio} "
            f"keep_ratio={args.keep_ratio} num_sinks={args.num_sinks} "
            f"lagkv_n_sink={args.lagkv_n_sink} lagkv_lag_size={args.lagkv_lag_size} "
            f"qa_scorer={args.qa_scorer} base_ratio={args.base_ratio} "
            f"quest_page_size={args.quest_page_size} "
            f"log_kv_press={os.environ.get('LONGBENCH_LOG_KV_PRESS', '0')}"
        )
        if args.optimization == "lagkv_press":
            if args.lagkv_lag_size is None:
                print(
                    "[CP-TP] LagKV legacy mapping in use: "
                    f"--num_sinks={args.num_sinks} is being used as lagkv_lag_size. "
                    "Prefer explicit --lagkv_n_sink / --lagkv_lag_size."
                )
            else:
                print(
                    "[CP-TP] LagKV explicit params: "
                    f"lagkv_n_sink={args.lagkv_n_sink}, lagkv_lag_size={args.lagkv_lag_size}"
                )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    import numpy as np

    np.random.seed(42)
    import random

    random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    set_rotate_method(args.rotate_method)

    # Install fc wrappers so CommTransform.pre/post hooks fire during KV collectives
    from cope.utils import fc as fcwrap  # noqa: E402
    fcwrap.enable_comm_patch()

    if args.rotate_method == "alltoall" and args.optimization == "quant":
        try:
            from cope.methods import quantcp  # noqa: E402

            quantcp.patch_alltoall_packed_quant()
            if rank == 0:
                print("[CP-TP] Enabled quantcp packed alltoall quantization (scaling_mode=local)")
        except Exception as exc:
            if rank == 0:
                print(f"[CP-TP][WARN] Failed to patch alltoall quant: {exc}")

    if rank == 0:
        print(f"[CP-TP] Loading model from {args.model_name_or_path}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    mesh = init_device_mesh("cuda", (args.cp_size, args.tp_size), mesh_dim_names=("cp", "tp"))
    cp_mesh = mesh["cp"]
    tp_mesh = mesh["tp"]
    _cp_options.enable_load_balance = True

    if args.tp_size > 1:
        model = apply_model_tp(model, tp_mesh)
        dist.barrier()
        model.eval()
        if rank == 0:
            print(f"[CP-TP] Applied tensor parallelism tp_size={args.tp_size}")

    model = model.to(device).eval()
    quant_transform, recomp_transform, merge_transform, press_transform = setup_optimizations(
        args, model, rank,
    )

    data = load_manifest(args.data_file)
    data = filter_chunk(data, args.chunk_idx, args.chunk_amount)
    
    # Track processed samples by (index, input_hash) to handle duplicate indices
    # Use hash of input to uniquely identify samples even when indices are duplicated
    existing_samples = set()
    if args.save_file.exists():
        for item in load_manifest(args.save_file):
            sample_index = item.get("index")
            sample_input = item.get("input", "")
            # Create a hash of the input to uniquely identify the sample
            input_hash = hashlib.md5(sample_input.encode('utf-8')).hexdigest()
            existing_samples.add((sample_index, input_hash))
    
    # Pre-compute hashes for all data samples
    data_with_hashes = []
    for sample in data:
        sample_index = sample.get("index")
        sample_input = sample.get("input", "")
        input_hash = hashlib.md5(sample_input.encode('utf-8')).hexdigest()
        data_with_hashes.append((sample, sample_index, input_hash))
    
    # Count how many will be skipped
    num_to_skip = sum(1 for _, idx, hsh in data_with_hashes if (idx, hsh) in existing_samples)
    
    if rank == 0:
        print(f"[CP-TP] Processing {len(data)} samples (skipping {num_to_skip} existing)")

    total_samples = 0
    total_time = 0.0
    args.save_file.parent.mkdir(parents=True, exist_ok=True)

    for sample, sample_index, input_hash in data_with_hashes:
        # Skip if this exact (index, input) combination has been processed
        if (sample_index, input_hash) in existing_samples:
            continue
        prompt = sample["input"] if rank == 0 else None
        if rank == 0 and os.environ.get("LONGBENCH_LOG_KV_PRESS", "0") == "1":
            print(
                f"[CP-TP] Sample index={sample_index} "
                f"chars={len(prompt) if prompt is not None else 0} "
                f"max_new_tokens={args.max_new_tokens or args.tokens_to_generate}"
            )
        prompt = broadcast_prompt(prompt)
        start = time.time()
        try:
            generated_text, _, _ = run_inference_with_optimization(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                cp_mesh=cp_mesh,
                tp_mesh=tp_mesh,
                device=device,
                optimization=args.optimization,
                rank=rank,
                keep_ratio=args.keep_ratio,
                quant_transform=quant_transform,
                recomp_transform=recomp_transform,
                merge_transform=merge_transform,
                press_transform=press_transform,
                max_length=args.max_seq_length,
                max_new_tokens=args.max_new_tokens or args.tokens_to_generate,
                rotate_method=args.rotate_method,
                eviction_scope=args.eviction_scope,
                compression_ratio=args.compression_ratio,
                num_sinks=args.num_sinks,
                leverage_type=args.leverage_type,
                use_local_approximation=not args.no_local_approx,
                use_random_leverage=args.use_random_leverage,
            )
        except Exception as exc:
            if rank == 0:
                print(f"[CP-TP] Error on sample {sample['index']}: {exc}")
            dist.barrier()
            continue
        elapsed = time.time() - start
        total_time += elapsed
        total_samples += 1
        if rank == 0:
            record = {
                "index": sample["index"],
                "input": sample["input"],
                "outputs": sample.get("outputs", []),
                "others": sample.get("others", {}),
                "truncation": sample.get("truncation", -1),
                "length": sample.get("length", -1),
                "pred": generated_text,
            }
            save_prediction(args.save_file, record)
        dist.barrier()

    if rank == 0:
        print(f"[CP-TP] Completed {total_samples} samples in {total_time:.2f}s")

    cleanup_optimizations(merge_transform, press_transform)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
