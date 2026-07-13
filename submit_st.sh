#!/bin/bash
#SBATCH --job-name=st_burgers
#SBATCH --account=isaac-utk0420
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=0-06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=runs_st/%x_%j.out
set -e
cd $SLURM_SUBMIT_DIR
mkdir -p runs_st
export OMP_NUM_THREADS=8
source ~/torch_env/bin/activate
python train_st.py --pde burgers --trunk kan --embedding fourier --seed 0 --n_samples 1000 --n_x 64 --n_t 50 --epochs 400
python train_st.py --pde burgers --trunk mlp --embedding fourier --seed 0 --n_samples 1000 --n_x 64 --n_t 50 --epochs 400
python make_fedonet_figure.py --pde burgers --emb fourier --seed 0
