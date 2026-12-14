#!/bin/bash
#SBATCH --partition=shared-cpu,public-cpu
#SBATCH --job-name=ovr_train
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/ovr_train_%x_%A_%a.out
#SBATCH --error=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/ovr_train_%x_%A_%a.err
#SBATCH --array=1-26%8
#SBATCH --mail-type=END,FAIL

# Train the 6-class one-vs-rest decoder (leave-one-hotel-out) for one subject.
# One ROI per submission. Cortex is the long job (many voxels, Platt probabilities).
#
#   ROI=cortex        sbatch submit_train.sh
#   ROI=hippocampus   sbatch submit_train.sh
#   ONLY_SUBJECT=06 ROI=cortex sbatch --array=1 submit_train.sh
#   OVERWRITE=1 ROI=cortex sbatch submit_train.sh
#   No high-pass, separate tree (does not touch the 1/128 Hz fit):
#   OUTPUT_ROOT=.../decoder_space-video1_noHP HIGH_PASS_PERIOD=0 ROI=cortex sbatch --job-name=ovr_train_noHP submit_train.sh
#   No smoothing, separate tree (does not touch the 4 mm fit):
#   OUTPUT_ROOT=.../decoder_space-video1_MTL_nosmooth SMOOTHING_FWHM=0 ROI=cortex sbatch --job-name=ovr_ctx_nosmooth submit_train.sh
#   C=0.01 keeps its own folder (6class_delay4_C0p01, or C0p01_noHP):
#   SVC_C=0.01 ROI=cortex sbatch --job-name=ovr_train_C0p01 submit_train.sh
#   One multi-class SVC (not one-vs-rest), C=1, high-pass, video runs only, new tree:
#   SCHEME=multiclass SVC_C=1 OUTPUT_ROOT=.../decoder_space-video1_multiclass ROI=cortex sbatch --job-name=mc_train_ctx submit_train.sh
#   New cortex mask, separate tree, only the subjects listed in SUBJECTS:
#   MASK_SUFFIX=new SUBJECTS="06 07" OUTPUT_ROOT=.../decoder_space-video1_ctx-new ROI=cortex sbatch --array=1-2%8 --job-name=ovr_train_ctxnew submit_train.sh
#
# A subject whose video runs are not all in fmri_to_video1/outputs stops immediately.
# A subject that already has a finished training is left as it is, unless OVERWRITE=1.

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

echo "Train  subject=${subject}  roi=${ROI}  C=${SVC_C:-config}  solver=${SOLVER:-libsvm}  scheme=${SCHEME:-ovr}  high_pass_period=${HIGH_PASS_PERIOD:-config}  smoothing_fwhm=${SMOOTHING_FWHM:-config}  mask_suffix=${MASK_SUFFIX:-original}  mask_stem=${MASK_STEM:-roi}  label_events=${LABEL_EVENTS:-video}  output_root=${OUTPUT_ROOT:-config}  host=$(hostname)  date=$(date)"
args=(--config "${CODE}/config.json" --subject "${subject}" --roi "${ROI}")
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
python "${CODE}/train.py" "${args[@]}"
echo "Done train sub-${subject} ${ROI} $(date)"
