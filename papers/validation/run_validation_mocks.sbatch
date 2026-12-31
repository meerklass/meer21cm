#!/usr/bin/env bash
#SBATCH --job-name=meer21cm_val
#SBATCH --array=0-15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/val_%A_%a.out

set -euo pipefail

# Edit paths/env as needed for your cluster
CONDA_ENV="${CONDA_ENV:-meer21cm}"
VAL_DIR="${VAL_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRATCH:-/tmp}/meer21cm_validation}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
fi

mkdir -p "${OUTPUT_DIR}" logs

# 16 array tasks x 32 seeds = 512 seeds (~11 GiB/worker, ~25 s/seed)
SEEDS_PER_TASK=32
SEED_START=$(( SLURM_ARRAY_TASK_ID * SEEDS_PER_TASK ))
SEED_END=$(( SEED_START + SEEDS_PER_TASK ))

python "${VAL_DIR}/run_validation_mocks.py" \
    --output-dir "${OUTPUT_DIR}" \
    --seed-start "${SEED_START}" \
    --seed-end "${SEED_END}" \
    --n-workers "${SLURM_CPUS_PER_TASK:-4}" \
    --grid-scheme cic \
    --n-fg 5 \
    --resume
