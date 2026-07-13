#!/bin/bash
#SBATCH --job-name=st_all
#SBATCH --account=isaac-utk0420
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=0-16:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=runs_st/%x_%j.out
set -e
cd $SLURM_SUBMIT_DIR
mkdir -p runs_st
export OMP_NUM_THREADS=8
source ~/torch_env/bin/activate

# Space-time IC->trajectory for the three time-evolving PDEs.
# Burgers: smooth. KS/L96: chaotic on a SHORT horizon (learnable window).
# Each PDE trains KAN + MLP, then makes the FEDONet-style figure.

# ---- Burgers (smooth, full field) ----
python train_st.py --pde burgers --trunk kan --embedding fourier --seed 0 \
    --n_samples 4000 --n_x 64 --n_t 50 --epochs 300 --weight_decay 1e-4 --patience 40
python train_st.py --pde burgers --trunk mlp --embedding fourier --seed 0 \
    --n_samples 4000 --n_x 64 --n_t 50 --epochs 300 --weight_decay 1e-4 --patience 40
python make_fedonet_figure.py --pde burgers --emb fourier --seed 0

# ---- KS (chaotic, short horizon T=8) ----
python train_st.py --pde ks --trunk kan --embedding fourier --seed 0 \
    --n_samples 4000 --n_x 64 --n_t 60 --epochs 300 --weight_decay 1e-4 --patience 40
python train_st.py --pde ks --trunk mlp --embedding fourier --seed 0 \
    --n_samples 4000 --n_x 64 --n_t 60 --epochs 300 --weight_decay 1e-4 --patience 40
python make_fedonet_figure.py --pde ks --emb fourier --seed 0

# ---- L96 (chaotic, short horizon T=0.5) ----
python train_st.py --pde l96 --trunk kan --embedding fourier --seed 0 \
    --n_samples 4000 --n_x 40 --n_t 50 --epochs 300 --weight_decay 1e-4 --patience 40
python train_st.py --pde l96 --trunk mlp --embedding fourier --seed 0 \
    --n_samples 4000 --n_x 40 --n_t 50 --epochs 300 --weight_decay 1e-4 --patience 40
python make_fedonet_figure.py --pde l96 --emb fourier --seed 0

echo "ALL DONE — figures in figs/fedonet_{burgers,ks,l96}.pdf"
