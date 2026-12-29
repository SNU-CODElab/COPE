# RULER evaluation

Run these commands from the COPE repository root using the [GPU benchmark environment](../README.md). Keep `COPE_ROOT` set when running the benchmark.

## Setup

```bash
export COPE_ROOT="$PWD"
git clone https://github.com/NVIDIA/RULER.git ../RULER
cp benchmarks/ruler/run_ruler.sh ../RULER/scripts/
cp benchmarks/ruler/pred/*.py ../RULER/scripts/pred/
cp benchmarks/ruler/data/template.py ../RULER/scripts/data/
cp benchmarks/ruler/data/synthetic/*.py ../RULER/scripts/data/synthetic/
cd ../RULER/scripts
```

RULER provides the task generators, configuration files and evaluation scripts. Check upstream dependencies in `../docker/requirements.txt`. The CP driver requires PyTorch with DTensor context parallelism.

```bash
python -m pip install nltk numpy requests pyyaml
python -c "import nltk; nltk.download('punkt')"
```

## Run

Configure a model in `config_models.sh` with `MODEL_FRAMEWORK=cp_tp`. For a Qwen2.5-7B-Instruct entry named `qwen2.5-7b-cptp`, run

```bash
bash run_ruler.sh qwen2.5-7b-cptp synthetic
```

See `METHOD_SPECS` in `run_ruler.sh` for the method sweep.

### Supported `--optimization` values

`baseline`, `quant` (local scaling only), `lagkv_press`, `lagkv_int8_hybrid`, `lagkv_int4_hybrid`, `lagkv_int2_hybrid`, `merge_kv_allgpu`, `merge_quant_allgpu_hybrid`.
