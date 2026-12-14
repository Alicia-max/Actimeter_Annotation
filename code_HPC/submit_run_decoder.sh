#!/bin/bash
#SBATCH --partition=shared-cpu
#SBATCH --job-name=run_decoder
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=20
#SBATCH --mem=24G
#SBATCH --output=logs/run_decoder_%x_%j.out
#SBATCH --error=logs/run_decoder_%x_%j.err

set -euo pipefail

SUBJECT=(11)
MASK="anatomical_cortical_mask.nii.gz"

source ~/miniconda3/etc/profile.d/conda.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
mkdir -p logs

# Limit low-level thread pools; sklearn/joblib own the parallelism
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

N_CLASSIFIERS=5
N_JOBS_PER_CLF=4   # 5 x 4 = 20 == --cpus-per-task

echo "=== run_decoder HPC ==="
echo "host=$(hostname)  date=$(date)"
echo "subject=${SUBJECT}  mask=${MASK}"
echo "SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-}"
echo "parallel-classifiers=${N_CLASSIFIERS}  n-jobs-per-classifier=${N_JOBS_PER_CLF}"

python run_decoder.py \
  --subject "${SUBJECT}" \
  --mask "${MASK}" \
  --label-mode video \
  --cv-groups hotel \
  --estimator svc_l2 \
  --screening-percentile 80 \
  --parallel-classifiers "${N_CLASSIFIERS}" \
  --n-jobs-per-classifier "${N_JOBS_PER_CLF}" \
  --skip-html \
  --verbose 1

echo "=== done $(date) ==="
