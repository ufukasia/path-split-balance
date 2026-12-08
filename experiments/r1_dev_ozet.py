# -*- coding: utf-8 -*-
"""Gelistirme (ya da sinama) kumesinde bir yontem varyantini rakiplerle karsilastirir.
Kullanim: r1_dev_ozet.py <onek: r1dev|r1> <yontem> <ayar,ayar,...> [rakip,rakip,...]
dT = yontem/rakip - 1 [%], bahce-gecis kumeli %95 GA; 'hizli' = yontemin hizli oldugu kosum sayisi."""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t
HERE = os.path.dirname(os.path.abspath(__file__))
pfx, M, ayars = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
riv = sys.argv[4].split(",") if len(sys.argv) > 4 else None


def ci(v):
    v = np.asarray(v, float)
    g = len(v)
    return float(v.mean()), (float(student_t.ppf(0.975, g - 1) * np.std(v, ddof=1) / np.sqrt(g)) if g > 1 else float("nan"))


for kind in ("grid", "rows"):
    for ay in ayars:
        d = os.path.join(HERE, "out", f"{pfx}_{kind}" if (pfx == "r1" and ay == "base") else f"{pfx}_{kind}_{ay}")
        D = defaultdict(dict)
        for f in glob.glob(os.path.join(d, "*.json")):
            r = json.load(open(f))
            D[(r["tag"], r["passname"], r["seed"])][r["planner"]] = r
        D = {k_: v for k_, v in D.items() if M in v}
        if not D:
            continue
        arms = sorted(set.intersection(*(set(v) for v in D.values())))
        print(f"\n=== {kind} / {ay}: {len(D)} eslesmis kosum; kollar: {', '.join(arms)} ===")
        print(f"{'kol':12s} {'gorev[h]':>9s} {'hasat[%]':>9s} {'cakisma[pl-sa]':>15s} {'kasa[pl-sa]':>12s} | {M} - kol: dT% [GA]  dHasat[yp]  hizli")
        for a in arms:
            rr = [v[a] for v in D.values()]
            line = (f"{a:12s} {np.mean([x['mission_s'] for x in rr]) / 3600:9.3f} {100 * np.mean([x['recall'] for x in rr]):9.2f} "
                    f"{np.mean([x.get('wait_conf', 0.0) for x in rr]) / 3600:15.2f} {np.mean([x.get('wait_bay', 0.0) for x in rr]) / 3600:12.2f} | ")
            if a != M and (riv is None or a in riv):
                cl = defaultdict(list)
                win = 0
                for (tag, ps, sd), v in D.items():
                    cl[(tag, ps)].append((100 * (v[M]["mission_s"] / v[a]["mission_s"] - 1), 100 * (v[M]["recall"] - v[a]["recall"])))
                    win += v[M]["mission_s"] < v[a]["mission_s"]
                V = np.array([np.mean(x, axis=0) for _, x in sorted(cl.items())])
                m, h = ci(V[:, 0])
                line += f"{m:+6.1f} [{m - h:+6.1f},{m + h:+6.1f}]  {V[:, 1].mean():+5.2f}  {win}/{len(D)}"
            print(line)
