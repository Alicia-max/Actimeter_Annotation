#!/bin/bash
#SBATCH --partition=shared-cpu
#SBATCH --job-name=ovr_dco
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/users/m/milloz/bids_etude/derivatives/logs/decode_only_%x_%A_%a.out
#SBATCH --error=/home/users/m/milloz/bids_etude/derivatives/logs/decode_only_%x_%A_%a.err
#SBATCH --array=1-26%10
#SBATCH --mail-type=END,FAIL

# Decoding stage only: apply the already fitted classifiers to rest, memoryT, memoryP,
# localiser and the memory questions, each scan with its own mask. No retraining.
# Scans that already have their outputs are left alone (OVERWRITE=1 redoes them); scans without
# preprocessed file / mask are skipped and listed in decoding/decoding_status.csv.
#   ROI=cortical sbatch submit_decode_only.sh
#   TASKS="localiser memoryP" ROI=hippocampal sbatch submit_decode_only.sh
#   ONLY_SUBJECT=06 ROI=cortical sbatch --array=1 submit_decode_only.sh

set -euo pipefail

subjects=(06 07 08 10 11 12 13 14 15 16 17 18 19 22 23 24 25 26 27 29 30 31 32 33 34 35)
ROI=${ROI:-cortical}
EXPERIMENT=${EXPERIMENT:-6class_delay4_C1}
subject=${ONLY_SUBJECT:-${subjects[$((SLURM_ARRAY_TASK_ID - 1))]}}

CODE=/home/users/m/milloz/bids_etude/code/linear_decoder
OUTPUT_ROOT=${OUTPUT_ROOT:-/home/users/m/milloz/bids_etude/derivatives/linear_decoder}

source ~/myenv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "Array ${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}  decode-only  subject=${subject}  roi=${ROI}  experiment=${EXPERIMENT}_noFD  tasks=${TASKS:-all}  host=$(hostname)  date=$(date)"

args=(--config "${CODE}/config.json" --subject "${subject}" --roi "${ROI}"
      --experiment "${EXPERIMENT}" --output-root "${OUTPUT_ROOT}" --decode-only)
if [[ -n "${TASKS:-}" ]]; then args+=(--tasks ${TASKS}); fi
if [[ -n "${OVERWRITE:-}" ]]; then args+=(--overwrite); fi

python "${CODE}/binary_decoder.py" "${args[@]}"
echo "Done decoding sub-${subject} $(date)"
