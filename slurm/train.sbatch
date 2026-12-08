#!/bin/bash
#SBATCH -J hexapod-ppo
#SBATCH -p cpu
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 5:00:00
#SBATCH -o logs/%x-%j.out

module load conda/latest        
conda activate walker
export OMP_NUM_THREADS=1

python train.py --run-name "run_${SLURM_JOB_ID}" --n-envs $SLURM_CPUS_PER_TASK --steps ${STEPS:-1000000} ${RESUME:+--resume $RESUME} ${CONFIG:+--config $CONFIG}