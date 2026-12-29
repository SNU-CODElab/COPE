"""Command-line interface:

    python -m cope.selector.cli --hardware A5000 --model llama --cp 4 \
        --collective allgather --seq 32768 --objective fast-accurate --weight 0.5
"""
from __future__ import annotations
import argparse, json
from .selector import KVCacheSelector


def main():
    ap = argparse.ArgumentParser(description="Select a KV-cache compression method.")
    ap.add_argument("--hardware", required=True, help="A5000 | H100")
    ap.add_argument("--model", required=True, help="e.g. llama | qwen | Llama-3.1-8B-Instruct")
    ap.add_argument("--cp", type=int, required=True, help="context-parallel degree (2/4/8)")
    ap.add_argument("--collective", required=True, help="allgather | alltoall")
    ap.add_argument("--seq", type=int, required=True, help="sequence length")
    ap.add_argument("--objective", default="fast-accurate",
                    help="fastest | accurate | fast-accurate")
    ap.add_argument("--scalarization", default="weighted",
                    help="fast-accurate only: weighted | chebyshev | eps")
    ap.add_argument("--weight", type=float, default=0.5, help="w in [0,1] (weighted/chebyshev)")
    ap.add_argument("--budget", type=float, default=None, help="quality-loss budget (eps)")
    ap.add_argument("--all", action="store_true", help="print all ranked candidates")
    args = ap.parse_args()

    sel = KVCacheSelector.load()
    out = sel.select(args.hardware, args.model, args.cp, args.collective, args.seq,
                     objective=args.objective, scalarization=args.scalarization,
                     weight=args.weight, budget=args.budget)
    if not args.all:
        out.pop("candidates", None)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
