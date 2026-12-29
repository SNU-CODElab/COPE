# COPE

Official implementation of **Stop Betting on a Single KV Optimization: Configuration-Aware KV Optimization for Context-Parallel LLM Prefill** (AAAI 2027).

COPE selects a KV optimization for a given GPU, model, sequence length, context parallelism degree and communication strategy.

## Quick start

Run the pretrained selector on CPU from the repository root.

```bash
python -m pip install -r requirements.txt
python examples/run_selector.py
```

For a single prediction, use the command line.

```bash
python -m cope.selector.cli --hardware A5000 --model llama --cp 4 \
    --collective allgather --seq 32768 --objective fastest
```

## Repository layout

- [cope/](cope/) contains the KV methods, selector and shared utilities.
- [examples/](examples/) shows how to select a method and run prefill.
- [benchmarks/](benchmarks/) contains GPU prefill, RULER and LongBench v2 drivers.
- [results/](results/) contains [prefill latency](results/prefill/prefill_latency.csv), [RULER](results/accuracy/ruler/) and [LongBench v2](results/accuracy/longbench_v2/) measurements.
