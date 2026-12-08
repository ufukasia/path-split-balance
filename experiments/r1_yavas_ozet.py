import glob, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import t as st
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
RIV = {"grid": ("rowblock_r", "rowblock_rr", "greedy", "kdsteal", "rowblock", "psb"), "rows": ("rowblock_r", "rowblock_rr", "greedy", "rowblock", "psb")}
def load(d):
    D = defaultdict(dict)
    for f in glob.glob(os.path.join(OUT, d, "*.json")):
        r = json.load(open(f)); D[(r["tag"], r["passname"], r["seed"])][r["planner"]] = r
    return D
def cmp(D, A, B):
    cl, win, n = defaultdict(list), 0, 0
    for (tag, ps, sd), v in D.items():
        if A in v and B in v and sd in (1,2,3,4,5):
            cl[(tag, ps)].append(100*(v[A]["mission_s"]/v[B]["mission_s"]-1)); win += v[A]["mission_s"] < v[B]["mission_s"]; n += 1
    V = np.array([np.mean(x) for x in cl.values()]); g = len(V)
    h = st.ppf(.975, g-1)*V.std(ddof=1)/np.sqrt(g)
    return f"{V.mean():+6.1f} [{V.mean()-h:+6.1f},{V.mean()+h:+6.1f}] hizli {win}/{n}"
for kind in ("grid", "rows"):
    for ay in ("slowk", "slow"):
        D = load(f"r1_{kind}_{ay}")
        seeds = sorted({k[2] for k in D}); arms = sorted({a for v in D.values() for a in v})
        def m(a, f): v=[x[a][f] for x in D.values() if a in x]; return np.mean(v)
        nan = sum(1 for v in D.values() for r in v.values() if not np.isfinite(r["mission_s"]))
        print(f"\n== {kind} {ay}: kume={len(D)} tohum={seeds} nan={nan} k~{m('psb_b','k'):.1f}")
        print("  gorev h: " + " ".join(f"{a}={m(a,'mission_s')/3600:.2f}" for a in arms))
        print("  bekleme pl-sa: " + " ".join(f"{a}={m(a,'wait_conf')/3600:.1f}" for a in arms if 'wait_conf' in next(iter(D.values())).get(a, {})))
        print("  hasat: " + " ".join(f"{a}={m(a,'recall'):.4f}" for a in arms))
        for b in RIV[kind]:
            if b in arms: print(f"  psb_b - {b:12s} {cmp(D,'psb_b',b)}")
