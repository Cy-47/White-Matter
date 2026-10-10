#!/bin/bash
#SBATCH --job-name=wm-schedule-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --partition=nlp_hiprio,nlp
#SBATCH --time=02:00:00
#SBATCH --time-min=00:15:00
#SBATCH --requeue
#SBATCH --signal=USR1@60
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR/src:$SLURM_SUBMIT_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [ "$#" -lt 4 ]; then
  echo "usage: sbatch studies/schedules/slurm/evaluate.sbatch MODEL DATA_DIR MODE OUTPUT_JSON [EVAL_OPTIONS...]" >&2
  exit 2
fi

OUTPUT=$4
MODEL=$1
DATA_DIR=$2
MODE=$3
shift 4
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$(dirname "$OUTPUT")/.torch/inductor}
STATUS=0
srun python -m studies.schedules.evaluate \
  --model "$MODEL" --data-dir "$DATA_DIR" --mode "$MODE" --output "$OUTPUT" "$@" || STATUS=$?
if [ "$STATUS" -eq 75 ]; then
  scontrol requeue "$SLURM_JOB_ID"
else
  exit "$STATUS"
fi
