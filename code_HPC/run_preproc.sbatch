#!/bin/bash
#SBATCH --job-name=preproc_video
#SBATCH --partition=public-cpu
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/users/m/milloz/preproc/logs/%x_%A_%a.out

# Not meant to be called directly: use  bash ~/code/submit_preproc.sh <subjects...>
# Each array task = one line "<subject> <session> <run>" of $TASKLIST.
read SUBJ SES RUNS < <(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKLIST")
export SUBJ SES RUNS
echo "Task $SLURM_ARRAY_TASK_ID: $SUBJ $SES run-$RUNS"

module load MATLAB/2022a
cd /home/users/m/milloz/code
matlab -nodisplay -nosplash -batch "Awake7T_fMRIpreproc"
