#!/bin/bash
# Submit video-task preprocessing for a list of subjects: one Slurm job per subject+run.
#
#   bash submit_preproc.sh sub-06 sub-07 sub-08
#   bash submit_preproc.sh subjects.txt          # text file, one subject per line
#   SES=ses-01 MAXPAR=10 bash submit_preproc.sh sub-06 sub-07
#   DRYRUN=1 bash submit_preproc.sh sub-06 sub-07   # only show what would be submitted
#
# Runs are discovered automatically (any task-video_run-XX_bold.nii.gz in <sub>/<ses>/func).
# Subjects with no video data are reported and skipped.

SRC=/home/users/m/milloz
SES=${SES:-ses-01}
MAXPAR=${MAXPAR:-10}      # max number of tasks running at the same time

if [ $# -eq 0 ]; then echo "usage: $0 sub-XX [sub-YY ...] | subjects.txt"; exit 1; fi

# subject list: a single existing file = list file, otherwise the arguments themselves
if [ $# -eq 1 ] && [ -f "$1" ]; then
    SUBJECTS=$(grep -v '^\s*#' "$1" | tr -s ' ,\t' '\n' | grep -v '^$')
else
    SUBJECTS=$(printf '%s\n' "$@" | tr ',' '\n')
fi

mkdir -p $SRC/preproc/logs
export TASKLIST=$SRC/preproc/logs/tasklist_$(date +%Y%m%d_%H%M%S).txt
: > "$TASKLIST"

for s in $SUBJECTS; do
    n=0
    for f in $SRC/$s/$SES/func/${s}_${SES}_task-video_run-*_bold.nii.gz; do
        [ -e "$f" ] || continue
        run=$(echo "$f" | sed -E 's/.*run-([0-9]+)_bold.*/\1/')
        # skip runs that are already finished
        if [ -e "$SRC/preproc/$s/$SES/func_run-$run/au${s}_${SES}_task-video_run-${run}_bold.nii" ]; then
            echo "$s run-$run: already done, skipping"; continue
        fi
        echo "$s $SES $run" >> "$TASKLIST"; n=$((n+1))
    done
    [ $n -eq 0 ] && echo "$s: nothing to submit (no video runs in $SES, or all done)"
done

N=$(wc -l < "$TASKLIST")
if [ "$N" -eq 0 ]; then echo "No tasks."; exit 0; fi
echo "Submitting $N task(s) (max $MAXPAR at once); task list: $TASKLIST"
cat "$TASKLIST"
if [ -n "$DRYRUN" ]; then echo "(DRYRUN: nothing submitted)"; exit 0; fi
sbatch --export=ALL,TASKLIST="$TASKLIST" --array=1-$N%$MAXPAR $SRC/code/run_preproc.sbatch
