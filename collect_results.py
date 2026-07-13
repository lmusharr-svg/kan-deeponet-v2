"""Assemble runs/*/eval.json into one table."""
import json, glob, csv, sys
rows = []
for f in glob.glob("runs/*/eval.json"):
    d = json.load(open(f))
    rows.append(d)
if not rows:
    print("no eval.json files yet"); sys.exit()
keys = sorted({k for r in rows for k in r})
w = csv.DictWriter(sys.stdout, fieldnames=keys)
w.writeheader()
for r in sorted(rows, key=lambda r: r["tag"]):
    w.writerow(r)
