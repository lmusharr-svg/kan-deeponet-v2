#!/bin/bash
# Re-run evaluation ONLY for the KAN v2 runs whose training succeeded but
# whose evaluate crashed (grid-size reload bug, now fixed). No retraining —
# the best.pt checkpoints already exist. Fast; can run on login node.
source ~/torch_env/bin/activate
cd /lustre/isaac24/proj/UTK0420/lamisa/kan-deeponet-v2
export JAX_PLATFORMS=cpu 2>/dev/null || true

for d in runs/ks_kan_*_v2 runs/darcy_kan_*_v2; do
    tag=$(basename "$d")
    if [ -f "$d/best.pt" ] && [ ! -f "$d/eval.json" ]; then
        echo ">>> recovering $tag"
        python evaluate.py --tag "$tag" --device cpu || echo "  FAILED $tag"
    fi
done
echo "done. Recollect: python collect_results.py > results_table.csv"
