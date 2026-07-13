#!/bin/bash
#SBATCH --job-name=ks_darcy_fix
#SBATCH --account=isaac-utk0420
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=0-10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-35%8
#SBATCH --output=runs/logs/%x_%A_%a.out
#SBATCH --error=runs/logs/%x_%A_%a.err
set -eo pipefail
cd $SLURM_SUBMIT_DIR
mkdir -p runs/logs

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
module load anaconda3/2024.06
source ~/torch_env/bin/activate

# Reruns ONLY the two broken panels from the first sweep:
#   * KS      — now with standardized data (chaotic_generators fix) and a
#               SMALLER n_skip so the one-step target is learnable
#   * Darcy   — with fewer samples so the slow sparse solve fits the wall
#
# 2 PDEs x 2 trunks x 3 embeddings x 3 seeds = 36 runs.
# NOTE: these use a NEW tag suffix so they don't collide with / get skipped
# by the old (broken) KS results. Old ks_* runs can be deleted separately.

PDES=(ks darcy)
TRUNKS=(mlp kan)
EMBS=(none fourier chebyshev)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
s=${SEEDS[$(( i % 3 ))]};   i=$(( i / 3 ))
e=${EMBS[$(( i % 3 ))]};    i=$(( i / 3 ))
t=${TRUNKS[$(( i % 2 ))]};  i=$(( i / 2 ))
pde=${PDES[$(( i % 2 ))]}

# per-PDE settings
if [ "$pde" = "ks" ]; then
    NSKIP=3            # was 10 (too hard); probe said <=5 needed
    NSAMPLES=2000
    EPOCHS=300         # chaotic fields need a longer budget
else               # darcy
    NSKIP=10           # ignored for non-chaotic, harmless
    NSAMPLES=500       # was 2000; the sparse solve is the bottleneck
    EPOCHS=200
fi

tag=${pde}_${t}_${e}_s${s}
if [ -f "runs/${tag}/eval.json" ]; then
    echo "SKIP ${tag} (already has eval.json)"; exit 0
fi

echo ">>> ${tag}  nskip=${NSKIP} nsamples=${NSAMPLES} epochs=${EPOCHS}  ($(date))"
python train.py --pde $pde --trunk $t --embedding $e --seed $s \
    --n_skip $NSKIP --n_samples $NSAMPLES --epochs $EPOCHS --device cpu
python evaluate.py --tag ${tag} --device cpu
echo "<<< ${tag} done ($(date))"
