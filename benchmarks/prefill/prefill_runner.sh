#!/bin/bash
# Sweep load-balanced prefill across methods, CP degrees and sequence lengths.

set -euo pipefail

# -------------------- user config --------------------
CP_SIZES="${CP_SIZES:-2 4 8}"
SEQ_LENS="${SEQ_LENS:-4096 8192 16384 32768 65536}"
BATCH="${BATCH:-1}"
WARMUP="${WARMUP:-3}"
REPO="${REPO:-Qwen/Qwen2.5-7B-Instruct}"

ROTATES="${ROTATES:-allgather alltoall}"
METHODS="${METHODS:-baseline quant-packed lagkv-press press-quant-hybrid merge-kv-allgpu merge-quant-allgpu-hybrid}"
LOAD_BALANCE="${LOAD_BALANCE:-1}"
CR_RATIOS="${CR_RATIOS:-0.5 0.3}"          # compression ratios swept for eviction/merge methods
QUANT_BITS="${QUANT_BITS:-8}"               # for press-quant-hybrid
QUANT_SCALING="${QUANT_SCALING:-local}"     # for press-quant-hybrid
BASE_DIR="${BASE_DIR:-}"

if [[ -n "$BASE_DIR" ]]; then
  RESULTS_DIR="${RESULTS_DIR:-$BASE_DIR/results_prefill_minimal_gqa}"
  LOGS_DIR="${LOGS_DIR:-$BASE_DIR/logs_prefill_minimal_gqa}"
  PROFILES_DIR="${PROFILES_DIR:-$BASE_DIR/nsys_profiles_prefill_minimal_gqa}"
else
  RESULTS_DIR="${RESULTS_DIR:-results_prefill_minimal_gqa}"
  LOGS_DIR="${LOGS_DIR:-logs_prefill_minimal_gqa}"
  PROFILES_DIR="${PROFILES_DIR:-nsys_profiles_prefill_minimal_gqa}"
fi
RUN_TIMEOUT_SEC="${RUN_TIMEOUT_SEC:-300}"        # 5 minutes default watchdog per run
MAX_TIMEOUT_RETRIES="${MAX_TIMEOUT_RETRIES:-0}"  # 0 means infinite retries on timeout
NO_NSYS="${NO_NSYS:-0}"                          # set 1 to skip nsys profiling

OOM_LOG="$LOGS_DIR/oom_failures.txt"
ERROR_LOG="$LOGS_DIR/other_failures.txt"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR" "$PROFILES_DIR"
touch "$OOM_LOG" "$ERROR_LOG"

STOP_REQUESTED=0

terminate_children () {
  local pids
  pids=$(jobs -pr || true)
  if [[ -n "${pids:-}" ]]; then
    echo "Stopping child processes: $pids"
    kill -TERM $pids 2>/dev/null || true
    sleep 1
    kill -KILL $pids 2>/dev/null || true
  fi
}

on_interrupt () {
  STOP_REQUESTED=1
  echo
  echo "Interrupt received. Terminating all processes for this script..."
  terminate_children
  exit 130
}

trap on_interrupt INT TERM

# Prefill drivers
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_BASELINE="${SCRIPT_DIR}/prefill_baseline.py"
SCRIPT_QUANT_PACKED="${SCRIPT_DIR}/prefill_quantcp.py"
SCRIPT_LAGKV_PRESS="${SCRIPT_DIR}/prefill_evictcp.py"
SCRIPT_PRESS_QUANT_HYBRID="${SCRIPT_DIR}/prefill_evictcp_quantcp_hybrid.py"
SCRIPT_MERGE_KV_ALLGPU="${SCRIPT_DIR}/prefill_mergecp.py"
SCRIPT_MERGE_QUANT_ALLGPU_HYBRID="${SCRIPT_DIR}/prefill_mergecp_quantcp_hybrid.py"

# -------------------- helpers --------------------
generate_name () {
  local method="$1"; shift
  local rotate="$1"; shift
  local extra="$*"
  local safe_extra
  safe_extra=$(echo "$extra" | tr ' ' '_' | tr '=' '-')
  local lb_tag=""
  if [[ "$LOAD_BALANCE" != "1" ]]; then
    lb_tag="_nolb"
  fi
  if [[ -n "$safe_extra" ]]; then
    echo "${method}${lb_tag}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}_${safe_extra}"
  else
    echo "${method}${lb_tag}_cp${CP_SIZE}_seq${SEQ_LEN}_--rotate_${rotate}"
  fi
}

method_enabled () {
  local target="$1"
  for method in $METHODS; do
    if [[ "$method" == "$target" ]]; then
      return 0
    fi
  done
  return 1
}

run_one () {
  local method="$1"; shift
  local rotate="$1"; shift
  local script="$1"; shift
  local args=("$@")

  local name
  name=$(generate_name "$method" "$rotate" "${args[@]}")

  local out_json="$RESULTS_DIR/${name}.json"
  local nsys_out="$PROFILES_DIR/${name}"
  local rep_path="${nsys_out}.nsys-rep"
  local log_file="$LOGS_DIR/${name}.log"

  echo "============================================================"
  echo "RUN: $method | CP=$CP_SIZE | Seq=$SEQ_LEN | rotate=$rotate"
  [[ ${#args[@]} -gt 0 ]] && echo "ARGS: ${args[*]}"
  echo "NAME: $name"
  echo "============================================================"

  # Skip if already done
  if [[ "$NO_NSYS" == "1" ]]; then
    if [[ -f "$out_json" ]]; then
      echo "  ✓ Skip (already completed): $out_json"
      echo
      return 0
    fi
  elif [[ -f "$out_json" && -f "$rep_path" ]]; then
    echo "  ✓ Skip (already completed)"
    echo "    $out_json"
    echo "    $rep_path"
    echo
    return 0
  fi

  # Skip if previously OOM
  if grep -Fxq "$name" "$OOM_LOG"; then
    echo "  ✓ Skip (previously marked OOM): $name"
    echo
    return 0
  fi

  local status=1
  local attempts=0
  while true; do
    if [[ "$STOP_REQUESTED" -eq 1 ]]; then
      echo "  ✗ Stop requested; aborting run: $name"
      return 130
    fi

    attempts=$((attempts + 1))
    echo "  Attempt #$attempts (timeout=${RUN_TIMEOUT_SEC}s)"

    set +e
    if [[ "$NO_NSYS" == "1" ]]; then
      timeout --foreground "${RUN_TIMEOUT_SEC}s" \
        env CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((CP_SIZE - 1)))" \
        torchrun \
          --nproc_per_node="$CP_SIZE" \
          --nnodes=1 \
          --node_rank=0 \
          --master_addr=localhost \
          --master_port=$((29500 + RANDOM % 1000)) \
          "$script" \
            --repo "$REPO" \
            --seq_len "$SEQ_LEN" \
            --batch "$BATCH" \
            --warmup "$WARMUP" \
            --rotate "$rotate" \
            --output "$out_json" \
            "${args[@]}" 2>&1 | tee "$log_file"
    else
      timeout --foreground "${RUN_TIMEOUT_SEC}s" \
        env CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((CP_SIZE - 1)))" \
        nsys profile \
          --trace=cuda,nvtx,osrt \
          --cuda-memory-usage=true \
          --force-overwrite=true \
          --output="$nsys_out" \
        torchrun \
          --nproc_per_node="$CP_SIZE" \
          --nnodes=1 \
          --node_rank=0 \
          --master_addr=localhost \
          --master_port=$((29500 + RANDOM % 1000)) \
          "$script" \
            --repo "$REPO" \
            --seq_len "$SEQ_LEN" \
            --batch "$BATCH" \
            --warmup "$WARMUP" \
            --rotate "$rotate" \
            --output "$out_json" \
            "${args[@]}" 2>&1 | tee "$log_file"
    fi
    status=${PIPESTATUS[0]}
    set -e

    # timeout returns 124
    if [[ "$status" -eq 124 ]]; then
      echo "  ⚠ Timeout after ${RUN_TIMEOUT_SEC}s: $name"
      rm -f "$out_json" "$rep_path"

      if [[ "$STOP_REQUESTED" -eq 1 ]]; then
        echo "  ✗ Stop requested; not retrying."
        return 130
      fi

      if [[ "$MAX_TIMEOUT_RETRIES" -gt 0 && "$attempts" -ge "$MAX_TIMEOUT_RETRIES" ]]; then
        echo "  ✗ Reached timeout retry limit ($MAX_TIMEOUT_RETRIES): $name"
        echo "$name (timeout after ${RUN_TIMEOUT_SEC}s, attempts=$attempts)" >> "$ERROR_LOG"
        return 1
      fi

      echo "  ↻ Retrying timed-out run..."
      sleep 2
      continue
    fi

    break
  done

  if [[ $status -ne 0 ]]; then
    if grep -qi "out of memory" "$log_file"; then
      echo "❌ OOM: $name"
      echo "$name" >> "$OOM_LOG"
    else
      echo "❌ ERROR (exit $status): $name"
      echo "$name (exit $status)" >> "$ERROR_LOG"
    fi
    rm -f "$out_json" "$rep_path"
    echo
    return 1
  fi

  sync
  echo "✓ DONE: $name"
  echo "  JSON  : $out_json"
  echo "  Log   : $log_file"
  echo
  sleep 1
}

# -------------------- main run --------------------
echo "=========================================="
echo "COMPREHENSIVE PREFILL TESTS"
echo "=========================================="
echo "CP_SIZES : $CP_SIZES"
echo "SEQ_LENS : $SEQ_LENS"
echo "BATCH    : $BATCH"
echo "WARMUP   : $WARMUP"
echo "REPO     : $REPO"
echo "ROTATES  : $ROTATES"
echo "METHODS  : $METHODS"
echo "CR_RATIOS: $CR_RATIOS"
echo "LOAD_BAL : $LOAD_BALANCE"
echo "NO_NSYS  : $NO_NSYS"
echo "------------------------------------------"
echo "Outputs:"
echo "  JSON  : $RESULTS_DIR/"
echo "  NSys  : $PROFILES_DIR/"
echo "  Logs  : $LOGS_DIR/"
echo "=========================================="
echo

fails=0

for cp in $CP_SIZES; do
  CP_SIZE="$cp"
  for seq in $SEQ_LENS; do
    SEQ_LEN="$seq"
    for rotate in $ROTATES; do
      lb_args=()
      if [[ "$LOAD_BALANCE" == "1" ]]; then
        lb_args+=(--load_balance)
      else
        lb_args+=(--no-load_balance)
      fi

      # 1) baseline
      if method_enabled "baseline"; then
        run_one "baseline" "$rotate" "$SCRIPT_BASELINE" "${lb_args[@]}" || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 2) quant-packed (INT8, scale packed in-band — no separate scaling_mode flag)
      if method_enabled "quant-packed"; then
        run_one "quant-packed" "$rotate" "$SCRIPT_QUANT_PACKED" "${lb_args[@]}" || fails=$((fails+1))
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 3) lagkv-press (eviction), swept over CR_RATIOS
      if method_enabled "lagkv-press"; then
        for cr in $CR_RATIOS; do
          run_one "lagkv-press" "$rotate" "$SCRIPT_LAGKV_PRESS" \
            "${lb_args[@]}" --compression_ratio "$cr" || fails=$((fails+1))
          [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        done
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 4) press-quant-hybrid (lagkv scorer + INT8 local quant), swept over CR_RATIOS
      if method_enabled "press-quant-hybrid"; then
        for cr in $CR_RATIOS; do
          run_one "press-quant-hybrid" "$rotate" "$SCRIPT_PRESS_QUANT_HYBRID" \
            "${lb_args[@]}" --compression_ratio "$cr" \
            --quant_bits "$QUANT_BITS" --quant_scaling "$QUANT_SCALING" || fails=$((fails+1))
          [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        done
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 5) merge-kv-allgpu (pairwise cosine-similarity KV merge), swept over CR_RATIOS
      if method_enabled "merge-kv-allgpu"; then
        for cr in $CR_RATIOS; do
          run_one "merge-kv-allgpu" "$rotate" "$SCRIPT_MERGE_KV_ALLGPU" \
            "${lb_args[@]}" --compression_ratio "$cr" || fails=$((fails+1))
          [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        done
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3

      # 6) merge-quant-allgpu-hybrid (merge + INT8 quant), swept over CR_RATIOS
      if method_enabled "merge-quant-allgpu-hybrid"; then
        for cr in $CR_RATIOS; do
          run_one "merge-quant-allgpu-hybrid" "$rotate" "$SCRIPT_MERGE_QUANT_ALLGPU_HYBRID" \
            "${lb_args[@]}" --compression_ratio "$cr" || fails=$((fails+1))
          [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
        done
      fi
      [[ "$STOP_REQUESTED" -eq 1 ]] && break 3
    done
  done
done

echo "=========================================="
echo "ALL DONE"
echo "=========================================="
echo "Failures: $fails"
echo "OOM log  : $OOM_LOG"
echo "Err log  : $ERROR_LOG"
echo
exit $fails
