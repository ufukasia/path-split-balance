# -*- coding: utf-8 -*-
"""Basari kapisi tablosu (notes/yontem-karti.md, Revizyon 2). Kullanim: r1_kapi.py <onek: r1|r1dev> [yontem=psb_b]
dT = yontem/rakip - 1 [%]; once bahce-gecis kumesinde ortalama, sonra kumeler arasi t-araligi (%95)."""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t
HERE = os.path.dirname(os.path.abspath(__file__))
pfx = sys.argv[1]
M = sys.argv[2] if len(sys.argv) > 2 else "psb_b"
FULL = {"grid": "full", "rows": "fullp"}          # tam model: yakinlik + degisken sure + kasa kuyrugu
RIV = {"grid": ("rowblock_r", "rowblock_rr", "greedy", "kdsteal"), "rows": ("rowblock_r", "rowblock_rr", "greedy")}
OLD = {"grid": "hgrid", "rows": "harvest"}        # temel modelde OR-Tools: makaledeki kayitlar (yalniz sinama)


def load(kind, ay):
    d = os.path.join(HERE, "out", f"{pfx}_{kind}" if (pfx == "r1" and ay == "base") else f"{pfx}_{kind}_{ay}")
    D = defaultdict(dict)
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        D[(r["tag"], r["passname"], r["seed"])][r["planner"]] = r
    if ay == "base" and pfx == "r1":
        for f in glob.glob(os.path.join(HERE, "out", OLD[kind], "*__ortools1.json")):
            r = json.load(open(f))
            key = (r["tag"], r["passname"], r["seed"])
            if key in D:
                D[key]["ortools1"] = r
    return D


def cmp(D, A, B, scope=None):
    cl, win, n = defaultdict(list), 0, 0
    for (tag, ps, sd), v in D.items():
        if A not in v or B not in v or (scope and ps != scope):
            continue
        cl[(tag, ps)].append((100 * (v[A]["mission_s"] / v[B]["mission_s"] - 1), 100 * (v[A]["recall"] - v[B]["recall"])))
        win += v[A]["mission_s"] < v[B]["mission_s"]
        n += 1
    if not cl:
        return None
    V = np.array([np.mean(x, axis=0) for _, x in sorted(cl.items())])
    g = len(V)
    h = float(student_t.ppf(0.975, g - 1) * np.std(V[:, 0], ddof=1) / np.sqrt(g)) if g > 1 else float("nan")
    return dict(m=float(V[:, 0].mean()), lo=float(V[:, 0].mean() - h), hi=float(V[:, 0].mean() + h), dr=float(V[:, 1].mean()), win=win, n=n, g=g)


def fmt(c):
    return "veri yok" if c is None else f"{c['m']:+6.1f} [{c['lo']:+6.1f},{c['hi']:+6.1f}]  hasat {c['dr']:+5.2f} yp  hizli {c['win']}/{c['n']} (g={c['g']})"


def mean(D, a, f):
    v = [x[a][f] for x in D.values() if a in x]
    return float(np.mean(v)) if v else float("nan")


ok = {}
for kind in ("grid", "rows"):
    Df, Db = load(kind, FULL[kind]), load(kind, "base")
    print(f"\n===== {kind}: tam model ({FULL[kind]}), {sum(M in v for v in Df.values())} kosum =====")
    print(f"gorev [h]: " + "  ".join(f"{a} {mean(Df, a, 'mission_s') / 3600:.3f}" for a in (M, "psb") + RIV[kind] + ("rowblock", "ortools1")))
    k1 = True
    for b in RIV[kind]:
        c = cmp(Df, M, b)
        p1, p2 = cmp(Df, M, b, "pass1"), cmp(Df, M, b, "sparse")
        good = c is not None and c["m"] <= -3.0 and c["hi"] < 0 and abs(c["dr"]) <= 0.3
        k1 &= good
        print(f"K1 {M} - {b:12s} {fmt(c)} | ilk gecis {p1['m'] if p1 else float('nan'):+.1f}, seyrek {p2['m'] if p2 else float('nan'):+.1f} -> {'GECTI' if good else 'KALDI'}")
    c = cmp(Df, M, "ortools1")
    good = c is not None and c["m"] <= 0.0
    k1 &= good
    print(f"K1 {M} - {'ortools1':12s} {fmt(c)} -> {'GECTI' if good else 'KALDI'}")
    ok[("K1", kind)] = k1
    k2 = True
    for b in RIV[kind]:
        p1, p2, cb = cmp(Df, M, b, "pass1"), cmp(Df, M, b, "sparse"), cmp(Db, M, b)
        k2 &= bool(p1 and p2 and cb and p1["m"] < 0 and p2["m"] < 0 and cb["m"] < 0)
        print(f"K2 temel model {M} - {b:12s} {fmt(cb)}")
    print(f"K2 temel model {M} - {'ortools1':12s} {fmt(cmp(Db, M, 'ortools1'))}")
    ok[("K2", kind)] = k2 and k1
    wm, wr = mean(Df, M, "wait_conf") / 3600, mean(Df, "rowblock_rr", "wait_conf") / 3600
    ca = cmp(Df, "psb", "rowblock_rr")
    abl = ca is not None and not (ca["m"] <= -3.0 and ca["hi"] < 0)
    ok[("K3a", kind)] = wm <= 1.25 * wr
    ok[("K3b", kind)] = abl
    print(f"K3 cakisma beklemesi [pl-sa]: {M} {wm:.2f}, rowblock_rr {wr:.2f}, psb {mean(Df, 'psb', 'wait_conf') / 3600:.2f} (oran {wm / max(wr, 1e-9):.2f}; esik 1.25) -> {'GECTI' if wm <= 1.25 * wr else 'KALDI'}")
    print(f"K3 ablasyon: psb - rowblock_rr {fmt(ca)} -> bu ailede K1 kosulu {'saglanmiyor' if abl else 'SAGLANIYOR'}")
    for a in ("psb_c", "psb_cs"):
        print(f"   ablasyon zinciri: {M} - {a:7s} {fmt(cmp(Df, M, a))}")
    print(f"   {M} - psb (tam model) {fmt(cmp(Df, M, 'psb'))}")
    c4 = cmp(Db, M, "psb")
    ok[("K4", kind)] = c4 is not None and c4["m"] <= 1.0
    print(f"K4 temel model {M} - psb {fmt(c4)} -> {'GECTI' if ok[('K4', kind)] else 'KALDI'}")
    for ay in ("var", "bay", "sep") + (("prox", "full") if kind == "rows" else ()):
        D = load(kind, ay)
        if any(M in v for v in D.values()):
            print(f"   ek ayar {ay:5s}: {M} - rowblock_rr {fmt(cmp(D, M, 'rowblock_rr'))} | - rowblock_r {cmp(D, M, 'rowblock_r')['m']:+.1f} | - psb {cmp(D, M, 'psb')['m']:+.1f} | - rowblock {cmp(D, M, 'rowblock')['m']:+.1f}")
print("\n===== KAPI =====")
print(f"K1 rakibe ustunluk : kare dikim {'GECTI' if ok[('K1', 'grid')] else 'KALDI'}, Tall Spindle {'GECTI' if ok[('K1', 'rows')] else 'KALDI'}")
print(f"K2 genelleme       : kare dikim {'GECTI' if ok[('K2', 'grid')] else 'KALDI'}, Tall Spindle {'GECTI' if ok[('K2', 'rows')] else 'KALDI'}")
print(f"K3 mekanizma       : bekleme {'GECTI' if ok[('K3a', 'grid')] and ok[('K3a', 'rows')] else 'KALDI'}; ablasyon (en az bir ailede psb K1'i saglamiyor) {'GECTI' if ok[('K3b', 'grid')] or ok[('K3b', 'rows')] else 'KALDI'}")
print(f"K4 zarar vermeme   : kare dikim {'GECTI' if ok[('K4', 'grid')] else 'KALDI'}, Tall Spindle {'GECTI' if ok[('K4', 'rows')] else 'KALDI'}")
