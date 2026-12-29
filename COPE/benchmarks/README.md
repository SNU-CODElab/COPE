# GPU benchmarks

The paper uses the NVIDIA PyTorch 25.04 container with CUDA 12.9. See [requirements.txt](requirements.txt) for the tested GPU environment. Configure model access before launching prefill.

```bash
python examples/run_prefill.py --method quantcp --cp 2 --seq 4096 --dry-run
```

Remove `--dry-run` on a two-GPU host to benchmark Qwen2.5-7B-Instruct. Use `--help` for all six methods. The [sweep driver](prefill/prefill_runner.sh) runs both collectives and uses Nsight Systems by default.

For [RULER](ruler/README.md) and [LongBench v2](longbench_v2/README.md), run `export COPE_ROOT="$PWD"` from the COPE root before applying the patches to each upstream checkout.
