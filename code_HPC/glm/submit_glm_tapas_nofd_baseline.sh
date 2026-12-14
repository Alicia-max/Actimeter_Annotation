#!/bin/bash
#SBATCH --partition=shared-cpu
#SBATCH --job-name=glm_tapas_nofd
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --output=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/glm_tapas_nofd_%x_%A_%a.out
#SBATCH --error=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/glm_tapas_nofd_%x_%A_%a.err
#SBATCH --array=1-26%6
#SBATCH --mail-type=FAIL

# TAPAS video GLM for every subject, without FD spike regressors.
# Motion parameters stay. Whole-brain maps go to derivatives/glm_tapas_noFD_baseline_wholebrain.
# Brain uses masks/sub-*_meanvideo1_mask.nii.gz. Hippocampus uses masks/s4_sub-*_MTL_mask_bin.nii.gz.
#
#   ROI=brain         sbatch submit_glm_tapas_nofd_baseline.sh
#   ROI=hippocampal   sbatch submit_glm_tapas_nofd_baseline.sh
#   ONLY_SUBJECT=26 ROI=brain sbatch --array=1 submit_glm_tapas_nofd.sh

set -euo pipefail

subjects=(06 07 08 10 11 12 13 14 15 16 17 18 19 22 23 24 25 26 27 29 30 31 32 33 34 35)
TASK=${TASK:-video}
ROI=${ROI:-brain}
if [[ -z "${ONLY_SUBJECT:-}" && -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "submit as an array, or set ONLY_SUBJECT" >&2
  exit 1
fi
subject=${ONLY_SUBJECT:-${subjects[$((SLURM_ARRAY_TASK_ID - 1))]}}

CODE="/home/users/m/milloz/scratch/bids_etude/code/glm"
if [[ ! -f "${CODE}/glm_tapas_nofd.py" ]]; then
  echo "glm_tapas_nofd.py not found in ${CODE}" >&2
  exit 1
fi

source ~/myenv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "subject=${subject} task=${TASK} roi=${ROI} model=tapas_noFD host=$(hostname) date=$(date)"

args=(--config "${CODE}/config_glm_tapas_nofd_baseline.json" --subject "${subject}" --task "${TASK}" --roi "${ROI}")
if [[ -n "${OVERWRITE:-}" ]]; then args+=(--overwrite); fi
python "${CODE}/glm_tapas_nofd.py" "${args[@]}"
echo "Done sub-${subject} ${TASK} ${ROI} tapas_noFD $(date)"
