#!/usr/bin/env python3
"""
Aggregate runs/*/eval.json and print, per system:
  - seed-averaged one-step rel-L2 for every trunk/embedding config
  - the best KAN config vs the best MLP+spectral config
  - the signed percentage gap (positive = KAN better), matching the abstract's convention

Usage:
    python verify_results.py                # scans runs/*/eval.json
    python verify_results.py path/to/runs   # custom root
"""
import json, glob, os, re, sys
from collections import defaultdict
from statistics import mean

ROOT = sys.argv[1] if len(sys.argv) > 1 else "runs"

# ---- robust key lookup: pipelines don't always agree on names ----
L2_KEYS  = ["onestep_rel_l2", "one_step_rel_l2", "rel_l2", "onestep_relL2"]
VPT_KEYS = ["valid_prediction_time", "vpt", "valid_pred_time"]

def pick(d, keys):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None

# tag looks like: {system}_{trunk}_{embedding}_s{seed}[_v2]
TAG_RE = re.compile(r"^(?P<sys>.+?)_(?P<trunk>kan|mlp)_(?P<emb>chebyshev|fourier|none)_s(?P<seed>\d+)(?P<ver>_v\d+)?$")

SPECTRAL = {"chebyshev", "fourier"}

records = []
for path in sorted(glob.glob(os.path.join(ROOT, "*", "eval.json"))):
    with open(path) as f:
        d = json.load(f)
    tag = d.get("tag") or os.path.basename(os.path.dirname(path))
    m = TAG_RE.match(tag)
    if not m:
        print(f"[skip] unparseable tag: {tag}", file=sys.stderr)
        continue
    l2 = pick(d, L2_KEYS)
    if l2 is None:
        print(f"[warn] no rel-L2 in {path}", file=sys.stderr)
        continue
    records.append({
        "sys": m["sys"], "trunk": m["trunk"], "emb": m["emb"],
        "seed": m["seed"], "ver": m["ver"] or "", "l2": float(l2),
    })

if not records:
    sys.exit(f"No parseable eval.json under {ROOT}/*/")

# average over seeds, keeping (system, trunk, emb, version) as the config key
groups = defaultdict(list)
for r in records:
    groups[(r["sys"], r["trunk"], r["emb"], r["ver"])].append(r["l2"])
avg = {k: mean(v) for k, v in groups.items()}
nseed = {k: len(v) for k, v in groups.items()}

systems = sorted({k[0] for k in avg})

print(f"\n{'='*64}\nSeed-averaged one-step rel-L2 by config\n{'='*64}")
for s in systems:
    print(f"\n[{s}]")
    for (sy, tr, emb, ver), v in sorted(avg.items()):
        if sy == s:
            label = f"{tr}_{emb}{ver}"
            print(f"    {label:<22} {v:.4f}  (n={nseed[(sy,tr,emb,ver)]})")

print(f"\n{'='*64}\nKAN vs best MLP+spectral  (abstract convention)\n{'='*64}")
print(f"{'system':<12} {'best KAN':<22} {'best MLP+spec':<22} {'gap':>10}")
for s in systems:
    kan  = {k: v for k, v in avg.items() if k[0] == s and k[1] == "kan"}
    mlps = {k: v for k, v in avg.items() if k[0] == s and k[1] == "mlp" and k[2] in SPECTRAL}
    if not kan or not mlps:
        print(f"{s:<12} incomplete (kan={bool(kan)}, mlp+spec={bool(mlps)})")
        continue
    bk = min(kan, key=kan.get);  bm = min(mlps, key=mlps.get)
    kv, mv = kan[bk], mlps[bm]
    # positive => KAN lower error => KAN better, relative to the worse of the two
    if kv < mv:
        gap = (mv - kv) / mv * 100
        winner = f"KAN better {gap:.1f}%"
    else:
        gap = (kv - mv) / kv * 100
        winner = f"MLP better {gap:.1f}%"
    bkl = f"{bk[1]}_{bk[2]}{bk[3]}"
    bml = f"{bm[1]}_{bm[2]}{bm[3]}"
    print(f"{s:<12} {bkl:<15}{kv:.4f}  {bml:<15}{mv:.4f}   {winner}")
