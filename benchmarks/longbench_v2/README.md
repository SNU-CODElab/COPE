# LongBench v2 evaluation

Run these commands from the COPE repository root using the [GPU benchmark environment](../README.md). Keep `COPE_ROOT` set when running the benchmark.

## Setup

```bash
export COPE_ROOT="$PWD"
git clone https://github.com/THUDM/LongBench.git ../LongBench
cp benchmarks/longbench_v2/longbench_eval_cp.py ../LongBench/longbench_eval_test.py
cp benchmarks/longbench_v2/{longbench_gqa_patch.py,longbench_runner.sh} ../LongBench/
cd ../LongBench
python -m pip install -r requirements.txt
```

The runner expects the driver under the filename `longbench_eval_test.py`. It uses the upstream model configurations and prompts and loads LongBench v2 from Hugging Face or a local `data.json` file.

## Run

The runner uses CP degree 4 and TP degree 2. The optional second argument limits the number of examples.

```bash
OPTIMIZATIONS="baseline quant" SAVE_DIR=longbench_results/qwen2.5 bash longbench_runner.sh Qwen/Qwen2.5-7B-Instruct
```

Set `COMPRESSION_RATIOS` to sweep token compression ratios for Evict-cp and Merge-cp.

### Supported `--optimization` values

`baseline`, `quant` (local scaling only), `lagkv_press`, `lagkv_int8_hybrid`, `merge_kv_allgpu`, `merge_quant_allgpu_hybrid`.
