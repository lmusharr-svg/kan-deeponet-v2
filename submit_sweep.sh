#!/bin/bash
#SBATCH --job-name=kandeeponet
#SBATCH --account=isaac-utk0420
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-53%8
#SBATCH --output=runs/logs/%x_%A_%a.out
#SBATCH --error=runs/logs/%x_%A_%a.err
set -eo pipefail
cd $SLURM_SUBMIT_DIR
mkdir -p runs/logs

module load anaconda3/2024.06
source ~/kanb_env/bin/activate     # env with torch (edit if you make a torch-only env)

# ---- experiment matrix: 3 PDEs x 2 trunks x 3 embeddings x 3 seeds = 54 ----
PDES=(ks burgers darcy)
TRUNKS=(mlp kan)
EMBS=(none fourier chebyshev)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
s=${SEEDS[$(( i % 3 ))]};            i=$(( i / 3 ))
e=${EMBS[$(( i % 3 ))]};            i=$(( i / 3 ))
t=${TRUNKS[$(( i % 2 ))]};          i=$(( i / 2 ))
pde=${PDES[$(( i % 3 ))]}

tag=${pde}_${t}_${e}_s${s}
if [ -f "runs/${tag}/eval.json" ]; then
  echo "SKIP ${tag} (already has eval.json)"; exit 0
fi

echo ">>> ${tag}"
python train.py --pde $pde --trunk $t --embedding $e --seed $s \
    --n_skip 10 --epochs 200 --device cuda
python evaluate.py --tag ${tag} --device cuda
