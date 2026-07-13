#!/bin/bash
#SBATCH --job-name=l96_sweep
#SBATCH --account=isaac-utk0420
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=0-08:00:00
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

# L96: the SECOND chaotic system, to test whether the KAN advantage seen on
# KS generalizes to chaos broadly, or is specific to KS's spatial multiscale
# structure. L96 = 40 coupled ODEs on a ring (temporal chaos, no rich spatial
# spectrum). 2 trunks x 3 embeddings x 3 seeds = 18 runs.
#
# Matches the KS-v2 config: n_skip=2, standardized data (chaotic_generators
# fix), 400 epochs, KAN uses grid extension. Same knobs so KS and L96 are
# directly comparable.

TRUNKS=(mlp kan)
EMBS=(none fourier chebyshev)
SEEDS=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
s=${SEEDS[$(( i % 3 ))]};   i=$(( i / 3 ))
e=${EMBS[$(( i % 3 ))]};    i=$(( i / 3 ))
t=${TRUNKS[$(( i % 2 ))]}

GRIDEXT=""
if [ "$t" = "kan" ]; then GRIDEXT="--grid_ext 150:10 300:20"; fi

tag=l96_${t}_${e}_s${s}
if [ -f "runs/${tag}/eval.json" ]; then echo "SKIP ${tag}"; exit 0; fi

echo ">>> ${tag}  ($(date))"
python train.py --pde l96 --trunk $t --embedding $e --seed $s \
    --n_skip 2 --n_samples 2000 --epochs 400 $GRIDEXT --device cpu
python evaluate.py --tag ${tag} --rollout_steps 20 --device cpu
echo "<<< ${tag} done ($(date))"
