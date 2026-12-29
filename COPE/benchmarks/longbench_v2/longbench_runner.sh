#!/bin/bash
# Run LongBench v2 with CP prefill and TP decode.
# Usage: bash longbench_runner.sh [model_name] [max_samples]
#   LAGKV_LAG_SIZE      - LagKV partition size (default: 128)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STOP_REQUESTED=0
on_interrupt() {
  STOP_REQUESTED=1
  echo
  echo "[INTERRUPT] Received Ctrl+C/termination signal. Stopping immediately."
  exit 130
}
trap on_interrupt INT TERM

export HF_TOKEN="${HF_TOKEN:-}"
MODEL_NAME=${1:-"Qwen/Qwen2.5-7B-Instruct"}
MAX_SAMPLES_ARG=${2:-""}
if [[ "${MAX_SAMPLES_ARG}" == MAX_SAMPLES=* ]]; then
  MAX_SAMPLES="${MAX_SAMPLES_ARG#MAX_SAMPLES=}"
else
  MAX_SAMPLES="${MAX_SAMPLES_ARG}"
fi

# Fixed CP/TP (8 GPUs total)
CP_SIZE=4
TP_SIZE=2
if [ -n "${ROTATE_METHODS:-}" ]; then
  IFS=' ' read -r -a ROTATE_METHODS <<< "${ROTATE_METHODS}"
else
  ROTATE_METHODS=("allgather")
fi

PRESS_METHODS=${PRESS_METHODS:-"lagkv_press"}
OPTIMIZATIONS=${OPTIMIZATIONS:-"merge_quant_allgpu_hybrid"}

if [[ "${OPTIMIZATIONS}" == "press" ]]; then
  OPTIMIZATIONS="${PRESS_METHODS}"
fi
KEEP_RATIO=${KEEP_RATIO:-0.7}
EVICT_KEEP_RATIOS=${EVICT_KEEP_RATIOS:-"0.7 0.8 0.9"}
SCALING_MODE=${SCALING_MODE:-local}
EVICTION_SCOPE=${EVICTION_SCOPE:-shard}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}
TEMPERATURE=${TEMPERATURE:-0.1}
SAVE_DIR=${SAVE_DIR:-"longbench_results/llama3.1"}
LOG_DIR=${LOG_DIR:-"${SAVE_DIR}/logs"}

# Press method settings
COMPRESSION_RATIO=${COMPRESSION_RATIO:-0.5}
COMPRESSION_RATIOS=${COMPRESSION_RATIOS:-"0.3 0.5"}
NUM_SINKS=${NUM_SINKS:-128}
LEVERAGE_TYPE=${LEVERAGE_TYPE:-kv_product}
NO_LOCAL_APPROX=${NO_LOCAL_APPROX:-0}
USE_RANDOM_LEVERAGE=${USE_RANDOM_LEVERAGE:-0}
LAGKV_N_SINK=${LAGKV_N_SINK:-16}
LAGKV_LAG_SIZE=${LAGKV_LAG_SIZE:-128}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
if [ -z "${MASTER_PORT:-}" ]; then
  if command -v shuf >/dev/null 2>&1; then
    export MASTER_PORT
    MASTER_PORT=$(shuf -i 30000-65000 -n 1)
  else
    export MASTER_PORT=$((30000 + RANDOM % 30000))
  fi
fi

export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,GRAPH}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-300}
export LONGBENCH_DIST_TIMEOUT=${LONGBENCH_DIST_TIMEOUT:-120}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export HF_HOME=${HF_HOME:-${HOME}/.cache}
export LONGBENCH_GQA_POSTCOMM=${LONGBENCH_GQA_POSTCOMM:-1}
export LONGBENCH_GQA_LOG_COMM=${LONGBENCH_GQA_LOG_COMM:-0}

mkdir -p "${SAVE_DIR}"

echo "=========================================="
echo "LongBench v2 CP+TP Runner"
echo "=========================================="
echo "Model: ${MODEL_NAME}"
echo "CP Size: ${CP_SIZE}, TP Size: ${TP_SIZE}"
echo "Rotate Methods: ${ROTATE_METHODS[*]}"
echo "Keep Ratio: ${KEEP_RATIO}"
echo "Evict Keep Ratios: ${EVICT_KEEP_RATIOS}"
echo "Scaling Mode: ${SCALING_MODE}"
echo "Eviction Scope: ${EVICTION_SCOPE}"
echo "Max New Tokens: ${MAX_NEW_TOKENS}"
echo "Temperature: ${TEMPERATURE}"
echo "Max Samples: ${MAX_SAMPLES:-all}"
echo "Optimizations: ${OPTIMIZATIONS}"
echo "Press Methods: ${PRESS_METHODS}"
echo "--- Press method settings ---"
echo "Compression Ratio: ${COMPRESSION_RATIO}"
echo "Compression Ratios (sweep): ${COMPRESSION_RATIOS}"
echo "Num Sinks: ${NUM_SINKS}"
echo "Leverage Type: ${LEVERAGE_TYPE}"
echo "No Local Approx: ${NO_LOCAL_APPROX}"
echo "Use Random Leverage: ${USE_RANDOM_LEVERAGE}"
echo "LagKV N Sink: ${LAGKV_N_SINK}"
echo "LagKV Lag Size: ${LAGKV_LAG_SIZE}"
echo "--- GQA patch ---"
echo "GQA Post-Comm Patch: ${LONGBENCH_GQA_POSTCOMM}"
echo "GQA Log Comm: ${LONGBENCH_GQA_LOG_COMM}"
echo "--- Output ---"
echo "Save Dir: ${SAVE_DIR}"
echo "Log Dir: ${LOG_DIR}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "=========================================="

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
}

print_rule() {
  printf '%*s\n' "${COLUMNS:-100}" '' | tr ' ' '-'
}

is_press_method() {
  local opt="$1"
  case "${opt}" in
    knorm_press|cur_press|cur_press_key|cur_press_value|lagkv_press|lagkv_int8_hybrid|merge_kv|merge_kv_allgpu|merge_quant_hybrid|merge_quant_allgpu_hybrid) return 0 ;;
    *) return 1 ;;
  esac
}

result_file_for() {
  local opt="$1"
  local rotate="$2"
  local cr="${3:-${COMPRESSION_RATIO}}"
  local model_slug
  model_slug=$(echo "${MODEL_NAME}" | tr '/' '_')
  local prefix="${SAVE_DIR}/${rotate}/${model_slug}_${opt}"
  if [ "${opt}" = "quant" ]; then
    echo "${prefix}_sm${SCALING_MODE}.jsonl"
  elif [ "${opt}" = "evict" ]; then
    echo "${prefix}_kr${KEEP_RATIO}.jsonl"
  elif [[ "${opt}" =~ ^(quant-evict)$ ]]; then
    echo "${prefix}_kr${KEEP_RATIO}_sm${SCALING_MODE}.jsonl"
  elif [[ "${opt}" =~ ^(quant-recomp)$ ]]; then
    echo "${prefix}_sm${SCALING_MODE}.jsonl"
  elif [[ "${opt}" =~ ^(evict-recomp)$ ]]; then
    echo "${prefix}_kr${KEEP_RATIO}.jsonl"
  elif [[ "${opt}" =~ ^(all-three)$ ]]; then
    echo "${prefix}_kr${KEEP_RATIO}_sm${SCALING_MODE}.jsonl"
  elif is_press_method "${opt}"; then
    echo "${prefix}_cr${cr}.jsonl"
  else
    echo "${prefix}.jsonl"
  fi
}

check_completed_samples() {
  local opt="$1"
  local rotate="$2"
  local cr="${3:-${COMPRESSION_RATIO}}"
  local result_file
  result_file=$(result_file_for "${opt}" "${rotate}" "${cr}")
  if [ -f "${result_file}" ]; then
    wc -l < "${result_file}" 2>/dev/null || echo "0"
  else
    echo "0"
  fi
}

target_samples_for_run() {
  if [ -n "${MAX_SAMPLES}" ]; then
    echo "${MAX_SAMPLES}"
  else
    echo "503"
  fi
}

print_checklist() {
  local target
  target=$(target_samples_for_run)

  echo
  print_rule
  echo "Run Checklist"
  print_rule
  printf "%-12s %-18s %-10s %-12s %-10s %s\n" "rotate" "optimization" "param" "progress" "status" "result"

  for rotate in "${ROTATE_METHODS[@]}"; do
    for opt in ${OPTIMIZATIONS}; do
      if [ "${opt}" = "evict" ]; then
        for kr in ${EVICT_KEEP_RATIOS}; do
          local completed status_label result_file
          KEEP_RATIO="${kr}"
          completed=$(check_completed_samples "${opt}" "${rotate}")
          result_file=$(result_file_for "${opt}" "${rotate}")
          if [ "${completed}" -ge "${target}" ] 2>/dev/null; then
            status_label="skip"
          elif [ "${completed}" -gt 0 ] 2>/dev/null; then
            status_label="resume"
          else
            status_label="run"
          fi
          printf "%-12s %-18s %-10s %-12s %-10s %s\n" \
            "${rotate}" "${opt}" "kr=${kr}" "${completed}/${target}" "${status_label}" "${result_file}"
        done
      elif is_press_method "${opt}"; then
        for cr in ${COMPRESSION_RATIOS}; do
          local completed status_label result_file
          completed=$(check_completed_samples "${opt}" "${rotate}" "${cr}")
          result_file=$(result_file_for "${opt}" "${rotate}" "${cr}")
          if [ "${completed}" -ge "${target}" ] 2>/dev/null; then
            status_label="skip"
          elif [ "${completed}" -gt 0 ] 2>/dev/null; then
            status_label="resume"
          else
            status_label="run"
          fi
          printf "%-12s %-18s %-10s %-12s %-10s %s\n" \
            "${rotate}" "${opt}" "cr=${cr}" "${completed}/${target}" "${status_label}" "${result_file}"
        done
      else
        local completed status_label result_file
        completed=$(check_completed_samples "${opt}" "${rotate}")
        result_file=$(result_file_for "${opt}" "${rotate}")
        if [ "${completed}" -ge "${target}" ] 2>/dev/null; then
          status_label="skip"
        elif [ "${completed}" -gt 0 ] 2>/dev/null; then
          status_label="resume"
        else
          status_label="run"
        fi
        printf "%-12s %-18s %-10s %-12s %-10s %s\n" \
          "${rotate}" "${opt}" "-" "${completed}/${target}" "${status_label}" "${result_file}"
      fi
    done
  done

  print_rule
  echo
}

run_eval() {
  local opt="$1"
  local rotate="$2"
  local cr="${3:-${COMPRESSION_RATIO}}"
  local model_slug
  model_slug=$(echo "${MODEL_NAME}" | tr '/' '_')
  local log_dir="${SAVE_DIR}/${rotate}/logs"
  mkdir -p "${log_dir}"
  local log_file="${log_dir}/${model_slug}_${opt}_kr${KEEP_RATIO}_sm${SCALING_MODE}_rot${rotate}.log"
  if is_press_method "${opt}"; then
    log_file="${log_dir}/${model_slug}_${opt}_cr${cr}_rot${rotate}.log"
  fi
  local completed
  completed=$(check_completed_samples "${opt}" "${rotate}" "${cr}")
  local target
  target=$(target_samples_for_run)
  local attempt=0
  local result_file
  result_file=$(result_file_for "${opt}" "${rotate}" "${cr}")

  if [ "${completed}" -ge "${target}" ] 2>/dev/null; then
    log "✅ ${opt} (${rotate}) already completed (${completed}/${target}) - skipping"
    log "   result: ${result_file}"
    return 0
  fi

  if [ "${completed}" -gt 0 ] 2>/dev/null; then
    log "↻ Resuming ${opt} (${rotate}) from ${completed}/${target}"
    log "   result: ${result_file}"
  else
    log "▶ Starting fresh ${opt} (${rotate}) target=${target}"
    log "   result: ${result_file}"
  fi

  while [ "${completed}" -lt "${target}" ]; do
    if [ "${STOP_REQUESTED}" -eq 1 ]; then
      log "⏹️ Stop requested - ending without retries."
      return 130
    fi

    attempt=$((attempt + 1))
    log "Starting: ${opt} (${rotate}) attempt=${attempt} completed=${completed}/${target}"

    local cmd_args=(
      --model "${MODEL_NAME}"
      --optimization "${opt}"
      --cp_size "${CP_SIZE}"
      --tp_size "${TP_SIZE}"
      --rotate_method "${rotate}"
      --keep_ratio "${KEEP_RATIO}"
      --scaling_mode "${SCALING_MODE}"
      --eviction_scope "${EVICTION_SCOPE}"
      --max_new_tokens "${MAX_NEW_TOKENS}"
      --temperature "${TEMPERATURE}"
      --save_dir "${SAVE_DIR}/${rotate}"
    )
    if [ -n "${MAX_SAMPLES}" ]; then
      cmd_args+=(--max_samples "${MAX_SAMPLES}")
    fi

    # Press-specific args
    if is_press_method "${opt}"; then
      cmd_args+=(--compression_ratio "${cr}")
      if [[ "${opt}" == cur_press || "${opt}" == cur_press_key || "${opt}" == cur_press_value ]]; then
        cmd_args+=(--num_sinks "${NUM_SINKS}")
        cmd_args+=(--leverage_type "${LEVERAGE_TYPE}")
        if [ "${NO_LOCAL_APPROX}" = "1" ]; then
          cmd_args+=(--no_local_approx)
        fi
        if [ "${USE_RANDOM_LEVERAGE}" = "1" ]; then
          cmd_args+=(--use_random_leverage)
        fi
      elif [[ "${opt}" == lagkv_press || "${opt}" == lagkv_int8_hybrid || "${opt}" == merge_kv || "${opt}" == merge_kv_allgpu || "${opt}" == merge_quant_hybrid || "${opt}" == merge_quant_allgpu_hybrid ]]; then
        cmd_args+=(--lagkv_n_sink "${LAGKV_N_SINK}")
        cmd_args+=(--lagkv_lag_size "${LAGKV_LAG_SIZE}")
      fi
    fi

    set +e
    STALL_TIMEOUT_SECS=${STALL_TIMEOUT_SECS:-30}
    torchrun \
      --standalone \
      --nproc_per_node=$((CP_SIZE * TP_SIZE)) \
      --master_port="${MASTER_PORT}" \
      "${SCRIPT_DIR}/longbench_eval_test.py" \
      "${cmd_args[@]}" > >(tee -a "${log_file}") 2>&1 &
    local run_pid=$!

    local last_size=-1
    local stalled_for=0
    while kill -0 "${run_pid}" 2>/dev/null; do
      sleep 5
      if [ "${STOP_REQUESTED}" -eq 1 ]; then
        kill -TERM "${run_pid}" 2>/dev/null
        break
      fi
      local cur_size
      cur_size=$(stat -c%s "${log_file}" 2>/dev/null || echo -1)
      if [ "${cur_size}" = "${last_size}" ]; then
        stalled_for=$((stalled_for + 5))
      else
        stalled_for=0
        last_size="${cur_size}"
      fi
      if [ "${stalled_for}" -ge "${STALL_TIMEOUT_SECS}" ]; then
        log "⏱️ Stall detected: no log output for ${STALL_TIMEOUT_SECS}s (${opt}/${rotate}) - killing and restarting"
        kill -TERM "${run_pid}" 2>/dev/null
        sleep 3
        kill -KILL "${run_pid}" 2>/dev/null
        break
      fi
    done
    wait "${run_pid}" 2>/dev/null
    local run_status=$?
    set -e

    completed=$(check_completed_samples "${opt}" "${rotate}" "${cr}")

    if [ "${completed}" -ge "${target}" ] 2>/dev/null; then
      log "✅ ${opt} (${rotate}) completed (${completed}/${target})"
      return 0
    fi

    if [ "${STOP_REQUESTED}" -eq 1 ]; then
      log "⏹️ Stop requested - ending without retries."
      return 130
    fi

    log "⚠️ ${opt} (${rotate}) incomplete (${completed}/${target}), torchrun_status=${run_status}. Retrying in 3s..."
    sleep 3
  done
}

print_checklist

for rotate in "${ROTATE_METHODS[@]}"; do
  mkdir -p "${SAVE_DIR}/${rotate}"
  for opt in ${OPTIMIZATIONS}; do
    if [ "${opt}" = "evict" ]; then
      for kr in ${EVICT_KEEP_RATIOS}; do
        KEEP_RATIO="${kr}" run_eval "${opt}" "${rotate}"
      done
    elif is_press_method "${opt}"; then
      for cr in ${COMPRESSION_RATIOS}; do
        run_eval "${opt}" "${rotate}" "${cr}"
      done
    else
      run_eval "${opt}" "${rotate}"
    fi
  done
done
