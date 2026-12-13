#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=12G
#SBATCH --time=02:00:00
#SBATCH --job-name=matrix-fi
set -eu
module purge
module load intel_h200_gpu
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
python_bin=$(python3 -c 'import json; print(json.load(open("config_v2.json"))["python"])')
"$python_bin" -B -m matrix.runner "$@"

