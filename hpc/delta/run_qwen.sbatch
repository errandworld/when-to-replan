#!/bin/bash
#SBATCH --job-name=qwen-27b
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=closest
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --constraint=scratch
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --output=hpc/delta/logs/slurm-%j.out
#
# qwen-27b on one Delta node: one Ollama server per GPU and one runner shard per server. Submit
# from the repository root with your GPU account:
#
#   sbatch -A <account> hpc/delta/run_qwen.sbatch                         # the test set, in README order
#   sbatch -A <account> hpc/delta/run_qwen.sbatch --set dev --per-cell 1   # one runner.run call instead
#
# With no arguments it runs the README's test-set order: main (run 1, capped), repeat (runs 2-3,
# capped), uncapped (run 4). Each step finishes on every shard before the next starts, because a
# later step splits a different scenario list into shards. Arguments replace the three steps with
# one runner.run call; the script adds --model, --shard and --worker. Submitting again resumes:
# finished episodes are skipped.
#
# Delta charges GPU hours used times the partition's charge factor (1.0 for gpuA100x4), so --time
# bounds one job at 4 x 16 = 64 GPU hours. Override with sbatch --time=HH:MM:SS.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit this with sbatch}"
if [[ ! -f hpc/delta/common.sh ]]; then
  echo "submit from the repository root" >&2
  exit 1
fi
source hpc/delta/common.sh
set +u  # conda's activation scripts read unset variables
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
set -u

# The cheap checks first, before any GPU time goes into loading models.
(($#)) || caps_are_set
resume_flag >/dev/null

logs="hpc/delta/logs/$SLURM_JOB_ID"
mkdir -p "$logs"
IFS=, read -ra gpus <<<"${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
n=${#gpus[@]}
base_port=$((20000 + SLURM_JOB_ID % 20000))
worker=${WORKER_PREFIX:-$USER-delta}
echo "job $SLURM_JOB_ID on $(hostname), $(date -Is): $n GPUs, commit $(git rev-parse HEAD), workers $worker-1..$n"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

servers=()
trap 'kill "${servers[@]}" 2>/dev/null || true' EXIT
for ((i = 0; i < n; i++)); do
  apptainer exec --nv --env "CUDA_VISIBLE_DEVICES=${gpus[i]}" --env "OLLAMA_HOST=127.0.0.1:$((base_port + i))" \
    --bind "$DELTA_BASE" "$OLLAMA_SIF" ollama serve >"$logs/ollama-$((i + 1)).log" 2>&1 &
  servers+=($!)
done
for ((i = 0; i < n; i++)); do
  wait_for_ollama $((base_port + i))
  check_ollama $((base_port + i))
  load_and_check $((base_port + i))
done
# Three tiny real calls through LiteLLM, made the way the runner makes them.
OLLAMA_API_BASE="http://127.0.0.1:$base_port" preflight --live

# One runner.run call per shard, all at once, with output in $logs/<step>-<shard>.log. Returns when
# every shard has finished, non-zero if any failed.
run_step() {
  local step=$1 flag pids=() status=0 i
  shift
  flag=$(resume_flag)
  echo "$(date -Is) $step: runner.run --model $MODEL $* $flag"
  for ((i = 0; i < n; i++)); do
    OLLAMA_API_BASE="http://127.0.0.1:$((base_port + i))" \
      python -u -m runner.run --model "$MODEL" "$@" ${flag:+"$flag"} \
      --shard "$((i + 1))/$n" --worker "$worker-$((i + 1))" >>"$logs/$step-$((i + 1)).log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[i]}" || { status=1; echo "$step: shard $((i + 1)) failed, see $logs/$step-$((i + 1)).log" >&2; }
  done
  echo "$(date -Is) $step: finished, status $status"
  return "$status"
}

if (($#)); then
  run_step custom "$@"
else
  run_step main --set test
  run_step repeat --set test --per-cell 5 --runs 3
  run_step uncapped --set test --per-cell 5 --runs 4 --uncapped
fi
echo "$(date -Is) done"
