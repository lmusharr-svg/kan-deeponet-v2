#!/bin/bash
#SBATCH --job-name=ksdarcy2
#SBATCH --account=isaac-utk0420
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=0-12:00:00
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

# ------------------------------------------------------------------
# Reruns two panels into *_v2 tags — OLD RESULTS ARE NOT TOUCHED.
# New runs land in runs/<pde>_<trunk>_<emb>_sN_v2/, old ones stay put.
# ------------------------------------------------------------------
# KS    : n_skip=2 (was 3->10), epochs=400, KAN uses GRID EXTENSION
#         (its headline mechanism, unused so far). Target one-step < 0.05
#         so autoregressive rollout can survive.
# Darcy : n_samples=500 so the per-sample sparse solve fits the wall.
# ------------------------------------------------------------------

PDES=(ks darcy)
TRUNKS=(mlp kan)
EMBS=(none fourier chebyshev)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
s=${SEEDS[$(( i % 3 ))]};   i=$(( i / 3 ))
e=${EMBS[$(( i % 3 ))]};    i=$(( i / 3 ))
t=${TRUNKS[$(( i % 2 ))]};  i=$(( i / 2 ))
pde=${PDES[$(( i % 2 ))]}

GRIDEXT=""
if [ "$pde" = "ks" ]; then
    NSKIP=2; NSAMPLES=2000; EPOCHS=400
    if [ "$t" = "kan" ]; then GRIDEXT="--grid_ext 150:10 300:20"; fi
else
    NSKIP=10; NSAMPLES=500; EPOCHS=200
    if [ "$t" = "kan" ]; then GRIDEXT="--grid_ext 80:10"; fi
fi

tag=${pde}_${t}_${e}_s${s}_v2
if [ -f "runs/${tag}/eval.json" ]; then
    echo "SKIP ${tag} (already has eval.json)"; exit 0
fi

echo ">>> ${tag}  nskip=${NSKIP} nsamp=${NSAMPLES} ep=${EPOCHS} ext='${GRIDEXT}' ($(date))"
python train.py --pde $pde --trunk $t --embedding $e --seed $s \
    --n_skip $NSKIP --n_samples $NSAMPLES --epochs $EPOCHS $GRIDEXT \
    --suffix v2 --device cpu
python evaluate.py --tag ${tag} --device cpu
echo "<<< ${tag} done ($(date))"
