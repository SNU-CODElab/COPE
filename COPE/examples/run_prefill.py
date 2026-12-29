"""Launch a single load-balanced prefill benchmark on local GPUs."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "baseline": "baseline",
    "quantcp": "quantcp",
    "evictcp": "evictcp",
    "mergecp": "mergecp",
    "evictcp+q": "evictcp_quantcp_hybrid",
    "mergecp+q": "mergecp_quantcp_hybrid",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default="quantcp")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--cp", type=int, choices=[2, 4, 8], default=2)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--collective", choices=["allgather", "alltoall"], default="allgather")
    parser.add_argument("--cr", type=float, choices=[0.3, 0.5])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the command without loading PyTorch")
    args = parser.parse_args()
    if args.seq <= 0 or args.seq % (2 * args.cp):
        parser.error("For zigzag load balancing, sequence length must be a positive multiple of 2 × CP.")
    compress = args.method not in ("baseline", "quantcp")
    if not compress and args.cr is not None:
        parser.error("--cr applies only to eviction, merging and their hybrids")
    script = ROOT / "benchmarks/prefill" / f"prefill_{METHODS[args.method]}.py"
    if not script.is_file():
        parser.error(f"Missing driver {script}")
    suffix = f"_cr{args.cr or 0.5}" if compress else ""
    name = f"{args.model.split('/')[-1]}_{args.method}{suffix}_{args.collective}_cp{args.cp}_{args.seq}.json"
    output = args.output or ROOT / "results/generated/prefill" / name
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={args.cp}", str(script), "--repo", args.model,
           "--seq_len", str(args.seq), "--rotate", args.collective,
           "--load_balance", "--prefill_only", "--output", str(output.resolve())]
    if compress:
        cmd.extend(["--compression_ratio", str(args.cr or 0.5)])
    print(shlex.join(cmd), flush=True)
    if not args.dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
