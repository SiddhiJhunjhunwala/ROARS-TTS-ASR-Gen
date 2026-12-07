#!/bin/bash
#SBATCH --account=bhsw-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=01:30:00
#SBATCH --job-name=roars_whisper
#SBATCH --output=%x_%j.log

source $HOME/miniforge3/bin/activate
conda activate roars
cd ~/roars
export ROARS_PATH_MAP="/Users/siddhijhunjhunwala/Downloads=$HOME/roars"
nvidia-smi
python roars_asr_local.py --runs whisper --stamp 20261203_223502
