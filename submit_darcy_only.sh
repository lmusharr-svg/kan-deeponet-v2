#!/bin/bash
#SBATCH --job-name=darcy_only
#SBATCH --account=isaac-utk0420
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-17%6
#SBATCH --output=runs/logs/%x_%A_%a.out
#SBATCH --error=runs/logs/%x_%A_%a.err
set -eo pipefail
cd $SLURM_SUBMIT_DIR
mkdir -p runs/logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
module load anaconda3/2024.06
source ~/torch_env/bin/activate

# Darcy ONLY: 2 trunks x 3 embeddings x 3 seeds = 18 runs.
# Decoupled from the big array so each gets a full 6h wall (the previous
# attempt was killed AFTER data-gen, BEFORE epoch 0 — a timing casualty,
# not a code bug). n_samples=500 keeps the sparse solve tractable.
# Fewer epochs (150) since Darcy is a smooth steady-state problem that
# converges faster than the chaotic/transient PDEs.

TRUNKS=(mlp kan)
EMBS=(none fourier chebyshev)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
s=${SEEDS[$(( i % 3 ))]};   i=$(( i / 3 ))
e=${EMBS[$(( i % 3 ))]};    i=$(( i / 3 ))
t=${TRUNKS[$(( i % 2 ))]}

GRIDEXT=""
if [ "$t" = "kan" ]; then GRIDEXT="--grid_ext 60:10"; fi

tag=darcy_${t}_${e}_s${s}_v2
if [ -f "runs/${tag}/eval.json" ]; then echo "SKIP ${tag}"; exit 0; fi
# clear any half-built dir from the killed attempt
rm -rf "runs/${tag}"

echo ">>> ${tag}  ($(date))"
python train.py --pde darcy --trunk $t --embedding $e --seed $s \
    --n_samples 500 --epochs 150 $GRIDEXT --suffix v2 --device cpu
python evaluate.py --tag ${tag} --rollout_steps 20 --device cpu
echo "<<< ${tag} done ($(date))"
