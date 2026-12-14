#!/bin/bash
#SBATCH --partition=shared-cpu
#SBATCH --job-name=ovr_dec
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/users/m/milloz/bids_etude/derivatives/logs/decoder_%x_%A_%a.out
#SBATCH --error=/home/users/m/milloz/bids_etude/derivatives/logs/decoder_%x_%A_%a.err
#SBATCH --array=1-26%10
#SBATCH --mail-type=END,FAIL

# Full pipeline for one subject (array task) and one ROI: train + leave-one-hotel-out
# evaluation + weight maps + pck + decoding of every other scan. See binary_decoder.py.
#
# Baseline (linear SVC, C = 1, one-hotel-out CV), one ROI per submission:
#   ROI=cortical    sbatch submit_decoder.sh
#   ROI=hippocampal sbatch submit_decoder.sh
# One subject only (test):
#   ONLY_SUBJECT=06 ROI=cortical sbatch --array=1 submit_decoder.sh
# Another C:  EXPERIMENT=6class_delay4_C0p1 ROI=cortical sbatch submit_decoder.sh
#
# Nothing already finished is overwritten: a complete training with identical inputs is
# reused (only missing decodings are made), one with different inputs stops with a message.
# OVERWRITE=1 forces a refit and a new decoding.
# The cortical decoders and the hippocampal decoders are separate jobs and separate folders.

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

echo "Array ${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}  subject=${subject}  roi=${ROI}  experiment=${EXPERIMENT}_noFD  host=$(hostname)  date=$(date)"

args=(--config "${CODE}/config.json" --subject "${subject}" --roi "${ROI}"
      --experiment "${EXPERIMENT}" --output-root "${OUTPUT_ROOT}")
if [[ -n "${OVERWRITE:-}" ]]; then args+=(--overwrite); fi
if [[ -n "${NO_PCK:-}" ]]; then args+=(--no-pck); fi

python "${CODE}/binary_decoder.py" "${args[@]}"
echo "Done sub-${subject} ${ROI} ${EXPERIMENT}_noFD $(date)"
