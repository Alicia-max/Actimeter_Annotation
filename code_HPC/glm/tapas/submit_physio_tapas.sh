#!/bin/bash
#SBATCH --partition=shared-cpu
#SBATCH --job-name=physio_tapas
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=1-26%6
#SBATCH --output=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/physio_tapas_%x_%A_%a.out
#SBATCH --error=/home/users/m/milloz/scratch/bids_etude/derivatives/logs/physio_tapas_%x_%A_%a.err

# TAPAS PhysIO cardiac RETROICOR for the video runs used by the native GLM.
# One array task = one subject. A run that already has multiple_regressors.txt is skipped.
# Subjects are those with a pulse file for every GLM video run (same order as
# PHYSIO_TAPAS in submit_glm_native.sh):
#   06 07 08 10 11 12 13 14 15 16 17 18 19 22 23 24 25 26 27 29 30 31 32 33 34 35
#   sbatch submit_physio_tapas.sh
#   ONLY_SUBJECT=26 sbatch --array=1 submit_physio_tapas.sh
set -euo pipefail

subjects=(06 07 08 10 11 12 13 14 15 16 17 18 19 22 23 24 25 26 27 29 30 31 32 33 34 35)
if [[ -z "${ONLY_SUBJECT:-}" && -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "submit as an array, or set ONLY_SUBJECT" >&2
  exit 1
fi
SUBJECT=${ONLY_SUBJECT:-${subjects[$((SLURM_ARRAY_TASK_ID - 1))]}}

echo "subject=${SUBJECT} host=$(hostname) date=$(date)"

CODE=/home/users/m/milloz/scratch/bids_etude/code/glm/tapas
PHYSIO_CODE=/home/users/m/milloz/tapas/PhysIO/code
source ~/myenv/bin/activate

mapfile -t JOBS < <(SUBJECT="${SUBJECT}" python - << 'PY'
import gzip, json, os
from pathlib import Path
import nibabel as nib

subject = os.environ["SUBJECT"]
root = Path("/home/users/m/milloz/scratch/bids_etude")
config = json.load(open(root / "code/linear_decoder/config.json"))
# config.json still records the other server. Preproc for this job is on scratch.
pre = root / "derivatives" / "preproc"
prefix = config["preproc_prefix"]
out = root / "derivatives/physio_tapas" / f"sub-{subject}" / "input"
out.mkdir(parents=True, exist_ok=True)
for run in config["runs_video"][subject]:
    name = f"sub-{subject}_ses-01_task-video_run-{run}"
    phys = root / f"sub-{subject}/ses-01/func/{name}_recording-cardiac_physio.tsv.gz"
    bold = pre / f"sub-{subject}/ses-01/func/{prefix}{name}_bold.nii.gz"
    if not phys.exists():
        raise SystemExit(f"missing pulse recording: {phys}")
    if not bold.exists():
        raise SystemExit(f"missing BOLD: {bold}")
    txt = out / f"{name}_cardiac.txt"
    if not txt.exists():
        with gzip.open(phys, "rt") as src, open(txt, "w") as dst:
            header = src.readline()
            if not header.startswith("PPG100C,"):
                raise SystemExit(f"{phys.name}: unexpected header {header!r}")
            for line in src:
                dst.write(line.split(",", 1)[0].strip() + "\n")
    n = int(nib.load(str(bold)).shape[-1])
    save_dir = out.parent / name
    print(f"{run}\t{n}\t{txt}\t{save_dir}")
PY
)

calls=()
for job in "${JOBS[@]}"; do
  IFS=$'\t' read -r run n txt savedir <<< "${job}"
  if [[ -f "${savedir}/multiple_regressors.txt" ]]; then
    echo "skip run ${run}: ${savedir}/multiple_regressors.txt already exists"
    continue
  fi
  mkdir -p "${savedir}"
  echo "run ${run}: ${n} volumes -> ${savedir}"
  calls+=("physio_tapas_scan('${txt}', '${savedir}', ${n});")
done

if [[ ${#calls[@]} -eq 0 ]]; then
  echo "sub-${SUBJECT}: TAPAS regressors already present"
  exit 0
fi

module load MATLAB/2022a
matlab -nodisplay -nosplash -batch "addpath('${CODE}'); addpath('/home/users/m/milloz/software/spm12'); addpath(genpath('${PHYSIO_CODE}')); ${calls[*]}"
echo "Done sub-${SUBJECT} $(date)"
