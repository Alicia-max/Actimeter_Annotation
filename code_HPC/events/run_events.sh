#!/bin/bash

#SBATCH --job-name events_hpc
#SBATCH --output /home/users/m/milloz/bids_etude/derivatives/logs/events_hpc_%j.out
#SBATCH --error /home/users/m/milloz/bids_etude/derivatives/logs/events_hpc_%j.err
#SBATCH --partition debug-cpu
#SBATCH --cpus-per-task 1
#SBATCH --time 15:00

source ~/myenv/bin/activate

python get_events.py --config config_events_vid.json
