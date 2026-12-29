#!/bin/bash
# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# container: docker.io/cphsieh/ruler:0.1.0
# bash run_ruler.sh MODEL_NAME BENCHMARK_NAME
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: $0 <model_name> $1 <benchmark_name>"
    exit 1
fi

# Global variable to track if interrupted
INTERRUPTED=0

# Cleanup function for graceful shutdown
cleanup_and_exit() {
    INTERRUPTED=1
    echo ""
    echo "=============================================="
    echo "Interrupted! Cleaning up all processes..."
    echo "=============================================="
    
    # Kill all related processes aggressively
    pkill -9 -f "torchrun" 2>/dev/null || true
    pkill -9 -f "cp_tp_infer.py" 2>/dev/null || true
    pkill -9 -f "call_api.py" 2>/dev/null || true
    pkill -9 -f "niah.py" 2>/dev/null || true
    pkill -9 -f "variable_tracking.py" 2>/dev/null || true
    pkill -9 -f "common_words_extraction.py" 2>/dev/null || true
    pkill -9 -f "freq_words_extraction.py" 2>/dev/null || true
    pkill -9 -f "qa.py" 2>/dev/null || true
    pkill -9 -f "prepare.py" 2>/dev/null || true
    pkill -9 -f "evaluate.py" 2>/dev/null || true
    pkill -9 -f "run.sh" 2>/dev/null || true
    
    # Kill any remaining child processes
    jobs -p | xargs -r kill -TERM 2>/dev/null || true
    sleep 1
    jobs -p | xargs -r kill -KILL 2>/dev/null || true
    
    echo "All processes terminated."
    exit 130  # Standard exit code for SIGINT
}

# Set up signal handlers
trap cleanup_and_exit SIGINT SIGTERM


# Get script directory for relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export MASTER_PORT=${MASTER_PORT:-$(shuf -i 30000-65000 -n 1)}
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,GRAPH}
export TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT:-1}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}
export NCCL_TIMEOUT=${NCCL_TIMEOUT:-300}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-eth0}
export NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export HF_HOME=${HF_HOME:-${HOME}/.cache}

echo "[run_ruler.sh] MASTER_PORT=${MASTER_PORT}"
echo "[run_ruler.sh] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[run_ruler.sh] NCCL_DEBUG=${NCCL_DEBUG} NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS}"
echo "[run_ruler.sh] TORCH_NCCL_BLOCKING_WAIT=${TORCH_NCCL_BLOCKING_WAIT} TORCH_NCCL_ASYNC_ERROR_HANDLING=${TORCH_NCCL_ASYNC_ERROR_HANDLING}"
echo "[run_ruler.sh] NCCL_TIMEOUT=${NCCL_TIMEOUT}"
echo "[run_ruler.sh] NCCL_IB_DISABLE=${NCCL_IB_DISABLE} NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}"
echo "[run_ruler.sh] NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL}"
echo "[run_ruler.sh] HF_HOME=${HF_HOME}"

# Helper to resolve user-provided paths to absolute paths when the files exist locally.
resolve_local_path() {
    local input_path="$1"
    local base_dir="$2"

    # Empty path → return empty
    if [ -z "$input_path" ]; then
        echo ""
        return
    fi

    # Remote repo ids (contain ://) should pass through unchanged
    if [[ "$input_path" == *"://"* ]]; then
        echo "$input_path"
        return
    fi

    # Inline Python to check both the provided path and base_dir/path
    local resolved
    if resolved=$(python3 - "$input_path" "$base_dir" <<'PY'
import os, sys
path = sys.argv[1]
base = sys.argv[2]

if os.path.exists(path):
    print(os.path.abspath(path))
    sys.exit(0)

candidate = os.path.join(base, path)
if os.path.exists(candidate):
    print(os.path.abspath(candidate))
    sys.exit(0)

sys.exit(1)
PY
    ); then
        echo "$resolved"
    else
        # Path does not exist locally; return original (likely HF repo id)
        echo "$input_path"
    fi
}


# Root Directories
GPUS="1" # GPU size for tensor_parallel.
ROTATE_METHOD="${ROTATE_METHOD:-allgather}"
ROOT_DIR="${ROOT_DIR:-benchmark_root/gqa_test}" # path that stores generated task samples and predictions.
# Convert MODEL_DIR to absolute path if it's relative
DEFAULT_MODEL_DIR="${SCRIPT_DIR}/../.."
if [ -z "${MODEL_DIR:-}" ]; then
    MODEL_DIR="${DEFAULT_MODEL_DIR}"
fi
# Resolve MODEL_DIR to absolute path, handling .. properly
if command -v realpath >/dev/null 2>&1; then
    MODEL_DIR="$(realpath -m "${MODEL_DIR}" 2>/dev/null || echo "${MODEL_DIR}")"
else
    if [[ "${MODEL_DIR:0:1}" != "/" ]]; then
        MODEL_DIR="$(cd "${SCRIPT_DIR}" && cd "${MODEL_DIR}" && pwd)"
    else
        MODEL_DIR="$(cd "${MODEL_DIR}" && pwd 2>/dev/null || echo "${MODEL_DIR}")"
    fi
fi
ENGINE_DIR="." # the path that contains individual engine folders from TensorRT-LLM.
BATCH_SIZE=1  # increase to improve GPU utilization
CP_SIZE="${CP_SIZE:-4}"
TP_SIZE="${TP_SIZE:-2}"
OPTIMIZATION="${OPTIMIZATION:-baseline}"
KEEP_RATIO="${KEEP_RATIO:-0.7}"
SCALING_MODE="${SCALING_MODE:-local}"
EVICTION_SCOPE="${EVICTION_SCOPE:-pre_shard}"
# GQA post-communication patch controls (enabled by default in this script)
RULER_GQA_POSTCOMM="${RULER_GQA_POSTCOMM:-1}"
RULER_GQA_LOG_COMM="${RULER_GQA_LOG_COMM:-1}"
SEQ_LENGTHS=${SEQ_LENGTHS:-131072}
# Inference parameters (matching call_api.py defaults)
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_K="${TOP_K:-32}"
TOP_P="${TOP_P:-1.0}"
export RULER_GQA_POSTCOMM
export RULER_GQA_LOG_COMM


# Model and Tokenizer
# config_models.sh/ MODEL_SELECT were written for non-`set -u` shells.
# Relax nounset temporarily, then restore strict mode.
set +u
source "${SCRIPT_DIR}/config_models.sh"
MODEL_NAME=${1}
MODEL_CONFIG=$(MODEL_SELECT ${MODEL_NAME} ${MODEL_DIR} ${ENGINE_DIR})
set -u
IFS=":" read MODEL_PATH MODEL_TEMPLATE_TYPE MODEL_FRAMEWORK TOKENIZER_PATH TOKENIZER_TYPE OPENAI_API_KEY GEMINI_API_KEY AZURE_ID AZURE_SECRET AZURE_ENDPOINT <<< "$MODEL_CONFIG"
if [ -z "${MODEL_PATH}" ]; then
    echo "Model: ${MODEL_NAME} is not supported"
    exit 1
fi

MODEL_PATH="$(resolve_local_path "${MODEL_PATH}" "${MODEL_DIR}")"
if [ -n "${TOKENIZER_PATH}" ]; then
    TOKENIZER_PATH="$(resolve_local_path "${TOKENIZER_PATH}" "${MODEL_DIR}")"
fi


export OPENAI_API_KEY=${OPENAI_API_KEY}
export GEMINI_API_KEY=${GEMINI_API_KEY}
export AZURE_API_ID=${AZURE_ID}
export AZURE_API_SECRET=${AZURE_SECRET}
export AZURE_API_ENDPOINT=${AZURE_ENDPOINT}


# Benchmark and Tasks
source "${SCRIPT_DIR}/config_tasks.sh"
BENCHMARK=${2}
declare -n TASKS=$BENCHMARK
if [ -z "${TASKS}" ]; then
    echo "Benchmark: ${BENCHMARK} is not supported"
    exit 1
fi

# Optional comma-separated task filter for quick subset tests.
# Example: TASK_FILTER="niah_single_1,cwe,qa_1"
TASK_FILTER="${TASK_FILTER:-}"
if [ -n "${TASK_FILTER}" ]; then
    IFS=',' read -r -a REQUESTED_TASKS <<< "${TASK_FILTER}"
    FILTERED_TASKS=()
    for req in "${REQUESTED_TASKS[@]}"; do
        req="${req// /}"
        [ -z "${req}" ] && continue
        found=0
        for t in "${TASKS[@]}"; do
            if [ "${t}" = "${req}" ]; then
                FILTERED_TASKS+=("${t}")
                found=1
                break
            fi
        done
        if [ "${found}" -eq 0 ]; then
            echo "Warning: task '${req}' is not in benchmark '${BENCHMARK}', skipping."
        fi
    done
    if [ "${#FILTERED_TASKS[@]}" -eq 0 ]; then
        echo "Error: no valid tasks left after TASK_FILTER='${TASK_FILTER}'."
        exit 1
    fi
    TASKS=("${FILTERED_TASKS[@]}")
fi

# Note: This script processes ALL tasks from the benchmark by default
# The TASKS array contains all tasks defined in config_tasks.sh for the benchmark

# Progress tracking
TOTAL_METHODS=0
CURRENT_METHOD=0
TOTAL_TASKS=0
CURRENT_TASK=0

# Function to check if task is already complete
is_task_complete() {
    local pred_file="$1"
    local expected_samples="$2"
    
    if [ ! -f "${pred_file}" ]; then
        return 1  # Not complete
    fi
    
    # Count lines in prediction file (each line is a JSON object)
    local line_count=$(wc -l < "${pred_file}" 2>/dev/null || echo "0")
    
    # Check the expected sample count.
    if [ "${line_count}" -ge "${expected_samples}" ]; then
        return 0  # Complete
    else
        return 1  # Not complete
    fi
}

# Function to print progress
print_progress() {
    local method_label="$1"
    local seq_len="$2"
    local task="$3"
    local total_methods="$4"
    local current_method="$5"
    local total_tasks="$6"
    local current_task="$7"
    
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📊 Progress: Method ${current_method}/${total_methods} | SeqLen: ${seq_len} | Task: ${current_task}/${total_tasks}"
    echo "   Method: ${method_label:-default} | Sequence Length: ${seq_len} | Task: ${task}"
    echo "   Timestamp: $(date)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
}


if [ "$MODEL_FRAMEWORK" == "vllm" ]; then
    python "${SCRIPT_DIR}/pred/serve_vllm.py" \
        --model=${MODEL_PATH} \
        --tensor-parallel-size=${GPUS} \
        --dtype bfloat16 \
        --disable-custom-all-reduce \
        &

elif [ "$MODEL_FRAMEWORK" == "trtllm" ]; then
    python "${SCRIPT_DIR}/pred/serve_trt.py" \
        --model_path=${MODEL_PATH} \
        &

elif [ "$MODEL_FRAMEWORK" == "sglang" ]; then
    python -m sglang.launch_server \
        --model-path ${MODEL_PATH} \
        --tp ${GPUS} \
        --port 5000 \
        --enable-flashinfer \
        &

elif [ "$MODEL_FRAMEWORK" == "cp_tp" ]; then
    :

fi


# Function to run a single method for a single sequence length
run_method_for_seq_length() {
    local METHOD_LABEL="$1"
    local CUR_OPT="$2"
    local CUR_KEEP="$3"
    local CUR_SCALE="$4"
    local MAX_SEQ_LENGTH="$5"
    local method_num="$6"
    local total_methods="$7"
    local seq_num="$8"
    local total_seq_lengths="$9"
    
    if [ -z "${METHOD_LABEL}" ]; then
        RESULTS_ROOT="${ROOT_DIR}/${MODEL_NAME}"
        LOG_DIR="${ROOT_DIR}/${MODEL_NAME}/logs"
    else
        RESULTS_ROOT="${ROOT_DIR}/${MODEL_NAME}/${METHOD_LABEL}"
        LOG_DIR="${ROOT_DIR}/${MODEL_NAME}/logs/${METHOD_LABEL}"
    fi
    
    # Create log directory
    mkdir -p "${LOG_DIR}"
    
    RESULTS_DIR="${RESULTS_ROOT}/${BENCHMARK}/${MAX_SEQ_LENGTH}"
    DATA_DIR="${RESULTS_DIR}/data"
    PRED_DIR="${RESULTS_DIR}/pred"
    mkdir -p ${DATA_DIR}
    mkdir -p ${PRED_DIR}
    
    # Sequence length level log file
    local seq_log_file="${LOG_DIR}/seq_${MAX_SEQ_LENGTH}.log"
    local method_log_file="${LOG_DIR}/method.log"
    
    local total_tasks=${#TASKS[@]}
    local task_num=0
    local method_total_time=0
    
    {
        echo ""
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo "🔄 SeqLen ${seq_num}/${total_seq_lengths}: ${MAX_SEQ_LENGTH} | Method ${method_num}/${total_methods}: ${METHOD_LABEL:-default}"
        echo "   Optimization: ${CUR_OPT}, Keep Ratio: ${CUR_KEEP}, Scaling: ${CUR_SCALE}"
        echo "   Start Time: $(date)"
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo ""
    } | tee -a "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
    
    for TASK in "${TASKS[@]}"; do
        [ $INTERRUPTED -eq 1 ] && break
        
        task_num=$((task_num + 1))
        
        # Task-level log file
        local task_log_file="${LOG_DIR}/seq_${MAX_SEQ_LENGTH}_${TASK}.log"
        
        # Print progress (to console and logs)
        print_progress "${METHOD_LABEL}" "${MAX_SEQ_LENGTH}" "${TASK}" \
            "${total_methods}" "${method_num}" "${total_tasks}" "${task_num}" \
            | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
        
        # Check if task is already complete (resume functionality)
        local pred_file="${PRED_DIR}/${TASK}.jsonl"
        if is_task_complete "${pred_file}" "${NUM_SAMPLES}"; then
            {
                echo "✅ Task ${TASK} already complete (${NUM_SAMPLES} samples found). Skipping..."
            } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
            continue
        fi
        
        # Check if data needs to be prepared
        local data_file="${DATA_DIR}/${TASK}/validation.jsonl"
        if [ ! -f "${data_file}" ]; then
            {
                echo "📝 Preparing data for ${TASK}..."
            } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
            
            python "${SCRIPT_DIR}/data/prepare.py" \
                --save_dir ${DATA_DIR} \
                --benchmark ${BENCHMARK} \
                --task ${TASK} \
                --tokenizer_path ${TOKENIZER_PATH} \
                --tokenizer_type ${TOKENIZER_TYPE} \
                --max_seq_length ${MAX_SEQ_LENGTH} \
                --model_template_type ${MODEL_TEMPLATE_TYPE} \
                --num_samples ${NUM_SAMPLES} \
                ${REMOVE_NEWLINE_TAB} 2>&1 | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}" || {
                {
                    echo "❌ Data preparation failed for ${TASK}"
                } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
                continue
            }
        else
            {
                echo "✅ Data already prepared for ${TASK}. Skipping data preparation."
            } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
        fi
        
        [ $INTERRUPTED -eq 1 ] && break
        
        {
            echo "🚀 Running inference for ${TASK}..."
            echo "   Start Time: $(date)"
        } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"

        start_time=$(date +%s)
        inference_failed=0
        python "${SCRIPT_DIR}/pred/call_api.py" \
            --data_dir ${DATA_DIR} \
            --save_dir ${PRED_DIR} \
            --benchmark ${BENCHMARK} \
            --task ${TASK} \
            --server_type ${MODEL_FRAMEWORK} \
            --model_name_or_path ${MODEL_PATH} \
            --temperature ${TEMPERATURE} \
            --top_k ${TOP_K} \
            --top_p ${TOP_P} \
            --batch_size ${BATCH_SIZE} \
            --cp_size ${CP_SIZE} \
            --tp_size ${TP_SIZE} \
            --optimization ${CUR_OPT} \
            --keep_ratio ${CUR_KEEP} \
            --scaling_mode ${CUR_SCALE} \
            --rotate_method ${ROTATE_METHOD} \
            --eviction_scope ${EVICTION_SCOPE} \
            --max_seq_length ${MAX_SEQ_LENGTH} \
            ${STOP_WORDS} 2>&1 | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}" || {
                inference_failed=1
                if [ $INTERRUPTED -eq 1 ]; then
                    break
                fi
                {
                    echo "⚠️  Inference failed for ${TASK}, but continuing..."
                } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
            }
        [ $INTERRUPTED -eq 1 ] && break
        
        end_time=$(date +%s)
        time_diff=$((end_time - start_time))
        method_total_time=$((method_total_time + time_diff))
        if [ "${inference_failed}" -eq 0 ]; then
            {
                echo "✅ Completed ${TASK} in ${time_diff}s"
                echo "   End Time: $(date)"
            } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
        else
            {
                echo "❌ Failed ${TASK} after ${time_diff}s"
                echo "   End Time: $(date)"
            } | tee -a "${task_log_file}" "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
        fi
    done
    
    [ $INTERRUPTED -eq 1 ] && return
    
    {
        echo ""
        echo "📊 Running evaluation for ${METHOD_LABEL:-default} at sequence length ${MAX_SEQ_LENGTH}..."
    } | tee -a "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
    
    python "${SCRIPT_DIR}/eval/evaluate.py" \
        --data_dir ${PRED_DIR} \
        --benchmark ${BENCHMARK} 2>&1 | tee -a "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}" || {
        {
            echo "⚠️  Evaluation failed for ${METHOD_LABEL:-default} at sequence length ${MAX_SEQ_LENGTH}, but continuing..."
        } | tee -a "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
    }
    
    {
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "✅ Method ${METHOD_LABEL:-default} completed for seq length ${MAX_SEQ_LENGTH}"
        echo "   Total inference time: ${method_total_time} seconds"
        echo "   End Time: $(date)"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo ""
    } | tee -a "${seq_log_file}" "${method_log_file}" "${MAIN_LOG_FILE}"
}

run_benchmark_for_method() {
    local METHOD_LABEL="$1"
    local CUR_OPT="$2"
    local CUR_KEEP="$3"
    local CUR_SCALE="$4"
    local total_time=0
    local method_num="$5"  # Method number for progress tracking
    local total_methods="$6"  # Total methods for progress tracking

    if [ -z "${METHOD_LABEL}" ]; then
        RESULTS_ROOT="${ROOT_DIR}/${MODEL_NAME}"
        LOG_DIR="${ROOT_DIR}/${MODEL_NAME}/logs"
    else
        RESULTS_ROOT="${ROOT_DIR}/${MODEL_NAME}/${METHOD_LABEL}"
        LOG_DIR="${ROOT_DIR}/${MODEL_NAME}/logs/${METHOD_LABEL}"
    fi
    
    # Create log directory
    mkdir -p "${LOG_DIR}"
    
    # Method-level log file
    local method_log_file="${LOG_DIR}/method.log"
    local method_start_time=$(date +%s)
    
    # Log method start
    {
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo "🔄 Method ${method_num}/${total_methods}: ${METHOD_LABEL:-default}"
        echo "   Optimization: ${CUR_OPT}, Keep Ratio: ${CUR_KEEP}, Scaling: ${CUR_SCALE}"
        echo "   Start Time: $(date)"
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo ""
    } | tee -a "${method_log_file}" "${MAIN_LOG_FILE}"

    local total_seq_lengths=${#SEQ_LENGTHS[@]}
    seq_num=0
    
    for MAX_SEQ_LENGTH in "${SEQ_LENGTHS[@]}"; do
        [ $INTERRUPTED -eq 1 ] && break
        
        seq_num=$((seq_num + 1))
        run_method_for_seq_length "${METHOD_LABEL}" "${CUR_OPT}" "${CUR_KEEP}" "${CUR_SCALE}" \
            "${MAX_SEQ_LENGTH}" "${method_num}" "${total_methods}" "${seq_num}" "${total_seq_lengths}"
        
        [ $INTERRUPTED -eq 1 ] && break
    done

    local method_end_time=$(date +%s)
    local method_total_time=$((method_end_time - method_start_time))
    
    {
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "✅ Method ${METHOD_LABEL:-default} completed"
        echo "   Total method time: ${method_total_time} seconds"
        echo "   End Time: $(date)"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo ""
    } | tee -a "${method_log_file}" "${MAIN_LOG_FILE}"
}


# Setup main log file
MAIN_LOG_DIR="${ROOT_DIR}/${MODEL_NAME}/logs"
mkdir -p "${MAIN_LOG_DIR}"
MAIN_LOG_FILE="${MAIN_LOG_DIR}/main_$(date +%Y%m%d_%H%M%S).log"

if [ "$MODEL_FRAMEWORK" == "cp_tp" ]; then
    METHOD_SPECS=(
        "baseline:baseline:0.7:global"
        "quant_local:quant:0.7:local"
        "lagkv_press:lagkv_press:0.5:global"
    )

    TOTAL_METHODS=${#METHOD_SPECS[@]}
    TOTAL_SEQ_LENGTHS=${#SEQ_LENGTHS[@]}
    
    {
        echo ""
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo "🎯 Starting RULER Benchmark Evaluation"
        echo "   Model: ${MODEL_NAME}"
        echo "   Benchmark: ${BENCHMARK}"
        echo "   Execution Order: Sequence Length → Methods → Tasks"
        echo "   Total Sequence Lengths: ${TOTAL_SEQ_LENGTHS}"
        echo "   Total Methods: ${TOTAL_METHODS}"
        echo "   Total Tasks: ${#TASKS[@]}"
        echo "   Tasks: ${TASKS[*]}"
        echo "   Task Filter: ${TASK_FILTER:-<none>}"
        echo "   Samples per Task: ${NUM_SAMPLES}"
        echo "   RULER_GQA_POSTCOMM: ${RULER_GQA_POSTCOMM}"
        echo "   RULER_GQA_LOG_COMM: ${RULER_GQA_LOG_COMM}"
        echo "   Main Log File: ${MAIN_LOG_FILE}"
        echo "   Start Time: $(date)"
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo ""
    } | tee "${MAIN_LOG_FILE}"
    
    seq_num=0
    for MAX_SEQ_LENGTH in "${SEQ_LENGTHS[@]}"; do
        [ $INTERRUPTED -eq 1 ] && break
        
        seq_num=$((seq_num + 1))
        
        {
            echo ""
            echo "═══════════════════════════════════════════════════════════════════════════════════"
            echo "📏 Sequence Length ${seq_num}/${TOTAL_SEQ_LENGTHS}: ${MAX_SEQ_LENGTH}"
            echo "   Running all ${TOTAL_METHODS} methods for this sequence length..."
            echo "   Start Time: $(date)"
            echo "═══════════════════════════════════════════════════════════════════════════════════"
            echo ""
        } | tee -a "${MAIN_LOG_FILE}"
        
        CURRENT_METHOD=0
        for SPEC in "${METHOD_SPECS[@]}"; do
            [ $INTERRUPTED -eq 1 ] && break
            
            CURRENT_METHOD=$((CURRENT_METHOD + 1))
            IFS=":" read METHOD_LABEL CUR_OPT CUR_KEEP CUR_SCALE <<< "$SPEC"
            
            run_method_for_seq_length "${METHOD_LABEL}" "${CUR_OPT}" "${CUR_KEEP}" "${CUR_SCALE}" \
                "${MAX_SEQ_LENGTH}" "${CURRENT_METHOD}" "${TOTAL_METHODS}" "${seq_num}" "${TOTAL_SEQ_LENGTHS}"
            
            [ $INTERRUPTED -eq 1 ] && break
        done
        
        [ $INTERRUPTED -eq 1 ] && break
        
        {
            echo ""
            echo "═══════════════════════════════════════════════════════════════════════════════════"
            echo "✅ Completed all methods for sequence length ${MAX_SEQ_LENGTH}"
            echo "   End Time: $(date)"
            echo "═══════════════════════════════════════════════════════════════════════════════════"
            echo ""
        } | tee -a "${MAIN_LOG_FILE}"
    done
    
    {
        echo ""
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo "🎉 All sequence lengths and methods completed!"
        echo "   End Time: $(date)"
        echo "   Main Log File: ${MAIN_LOG_FILE}"
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo ""
    } | tee -a "${MAIN_LOG_FILE}"
else
    {
        echo ""
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo "🎯 Starting RULER Benchmark Evaluation"
        echo "   Model: ${MODEL_NAME}"
        echo "   Benchmark: ${BENCHMARK}"
        echo "   Total Tasks: ${#TASKS[@]} (ALL tasks from benchmark)"
        echo "   Tasks: ${TASKS[*]}"
        echo "   Optimization: ${OPTIMIZATION}"
        echo "   Main Log File: ${MAIN_LOG_FILE}"
        echo "   Start Time: $(date)"
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo ""
    } | tee "${MAIN_LOG_FILE}"
    
    run_benchmark_for_method "" "${OPTIMIZATION}" "${KEEP_RATIO}" "${SCALING_MODE}" "1" "1"
    
    {
        echo ""
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo "🎉 Evaluation completed!"
        echo "   End Time: $(date)"
        echo "   Main Log File: ${MAIN_LOG_FILE}"
        echo "═══════════════════════════════════════════════════════════════════════════════════"
        echo ""
    } | tee -a "${MAIN_LOG_FILE}"
fi
