#!/bin/bash
#SBATCH --partition=shared-cpu,public-cpu
#SBATCH --job-name=ovr_decode
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/ovr_decode_%x_%A_%a.out
#SBATCH --error=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/ovr_decode_%x_%A_%a.err
#SBATCH --array=1-26%6
#SBATCH --mail-type=END,FAIL

# Apply an already trained decoder. No refit.
# Scans: rest (pre, post, post_second), memoryT, memoryP, localiser.
# A scan that is not on disk yet is skipped and listed in decoding/status.csv.
#
#   ROI=cortex        sbatch submit_decode.sh
#   ROI=hippocampus   sbatch submit_decode.sh
#   TASKS="rest localiser" ROI=cortex sbatch submit_decode.sh
#   ONLY_SUBJECT=06 ROI=hippocampus sbatch --array=1 submit_decode.sh
#   OVERWRITE=1 ROI=cortex sbatch submit_decode.sh
#   Match a no-high-pass training with the same OUTPUT_ROOT and HIGH_PASS_PERIOD=0.
#   Match a no-smoothing training with the same OUTPUT_ROOT and SMOOTHING_FWHM=0.
#   Match a C=0.01 training with the same SVC_C.
#   Match a new-mask training with the same MASK_SUFFIX, OUTPUT_ROOT, and SUBJECTS.
#
# Submit this after the matching train job. A subject with no classifiers stops.

set -euo pipefail

CODE=/home/users/m/milloz/scratch/bids_etude/code/decoder_video1
ROI=${ROI:-cortex}

source ~/myenv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ -n "${SUBJECTS:-}" ]]; then
    read -r -a subjects <<< "${SUBJECTS}"
else
    mapfile -t subjects < <(python -c 'import json; print("\n".join(json.load(open("'"${CODE}/config.json"'"))["subjects"]))')
fi
if [[ -n "${ONLY_SUBJECT:-}" ]]; then
    if [[ "${SLURM_ARRAY_TASK_ID:-1}" != "1" ]]; then
        echo "ONLY_SUBJECT=${ONLY_SUBJECT}: skipping array task ${SLURM_ARRAY_TASK_ID}"
        exit 0
    fi
    subject=${ONLY_SUBJECT#sub-}
else
    if (( SLURM_ARRAY_TASK_ID < 1 || SLURM_ARRAY_TASK_ID > ${#subjects[@]} )); then
        echo "Array task ${SLURM_ARRAY_TASK_ID} is outside the subject list (1-${#subjects[@]})"
        exit 1
    fi
    subject=${subjects[$((SLURM_ARRAY_TASK_ID - 1))]}
fi

echo "Decode  subject=${subject}  roi=${ROI}  tasks=${TASKS:-all}  roles=${ROLES:-all}  C=${SVC_C:-config}  scheme=${SCHEME:-ovr}  high_pass_period=${HIGH_PASS_PERIOD:-config}  smoothing_fwhm=${SMOOTHING_FWHM:-config}  mask_suffix=${MASK_SUFFIX:-original}  label_events=${LABEL_EVENTS:-video}  output_root=${OUTPUT_ROOT:-config}  host=$(hostname)  date=$(date)"
args=(--config "${CODE}/config.json" --subject "${subject}" --roi "${ROI}")
if [[ -n "${TASKS:-}" ]]; then args+=(--tasks ${TASKS}); fi
if [[ -n "${ROLES:-}" ]]; then args+=(--roles ${ROLES}); fi
if [[ -n "${OUTPUT_ROOT:-}" ]]; then args+=(--output-root "${OUTPUT_ROOT}"); fi
if [[ -n "${HIGH_PASS_PERIOD:-}" ]]; then args+=(--high-pass-period "${HIGH_PASS_PERIOD}"); fi
if [[ -n "${SMOOTHING_FWHM:-}" ]]; then args+=(--smoothing-fwhm "${SMOOTHING_FWHM}"); fi
if [[ -n "${SVC_C:-}" ]]; then args+=(--svc-C "${SVC_C}"); fi
if [[ -n "${MASK_SUFFIX:-}" ]]; then args+=(--mask-suffix "${MASK_SUFFIX}"); fi
if [[ -n "${MASK_STEM:-}" ]]; then args+=(--mask-stem "${MASK_STEM}"); fi
if [[ -n "${LABEL_EVENTS:-}" ]]; then args+=(--label-events "${LABEL_EVENTS}"); fi
if [[ -n "${SOLVER:-}" ]]; then args+=(--solver "${SOLVER}"); fi
if [[ -n "${SCHEME:-}" ]]; then args+=(--scheme "${SCHEME}"); fi
if [[ -n "${OVERWRITE:-}" ]]; then args+=(--overwrite); fi
python "${CODE}/decode.py" "${args[@]}"
echo "Done decode sub-${subject} ${ROI} $(date)"
