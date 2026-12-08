# -*- coding: utf-8 -*-
"""R1 revizyonu: hasat bolumunun butun sayilari ve tablolari ham kayitlardan.

Girdi : out/r1_grid*, out/r1_rows* (r1_factorial.py), out/hgrid, out/harvest (temel modelde OR-Tools),
        out/r1_sens_grid (r1_sens.py), out/r1_timing (r1_timing.py), out/r1_lb.json (r1_lb.py)
Cikti : makale/main.tex icindeki isaretli bloklar (% <<R1:ad>> ... % <<R1-END:ad>>) ve
        makale/supplementary.tex (tab:esm_rows govdesi), makale/figs/fig_latency.pdf
Istatistik: dT = A/B - 1 [%]; once bahce-gecis kumesinde ortalama, sonra kumeler arasi t-araligi (%95).
Kullanim: r1_numbers.py [--yaz]   (--yaz olmadan yalniz ozet basar)"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "out")
PAPER = os.environ.get("PSB_PAPER_DIR", os.path.join(HERE, "..", "generated"))   # manuscript folder with main.tex

M = "psb_b"
NAME = {"psb_b": "PSB-MT/R", "psb_b+static": "PSB-MT/R, no replanning", "psb": "trip-level assignment",
        "psb_c": "contiguous trip assignment", "psb_cs": "contiguous trips, fixed tour",
        "rowblock": "row bands", "rowblock_r": "fixed bands + replanning", "rowblock_rr": "rebanding",
        "kdsteal": "k-d+TO", "kd": "k-d", "greedy": "greedy", "ortools1": "OR-Tools 1\\,s",
        "ortools10": "OR-Tools 10\\,s", "psb_static": "trip-level, no replanning", "static": "trip-level, no replanning"}
GRID_TAGS = (("rect1ha", "notched 1.3\\,ha block"), ("osm1ha", "OSM-bounded 1.0\\,ha"), ("osm2ha", "OSM-bounded 2.0\\,ha"),
             ("osm3ha", "OSM-bounded 3.2\\,ha"), ("osm5ha", "OSM-bounded 5.4\\,ha"))
ROW_TAGS = (("syn1ha", "synthetic 1\\,ha"), ("osm1ha", "OSM-bounded 1.0\\,ha"), ("osm2ha", "OSM-bounded 2.0\\,ha"),
            ("osm3ha", "OSM-bounded 3.2\\,ha"))
PASS = (("pass1", "first harvesting pass (40\\% ripe)"), ("sparse", "sparse harvesting pass (15\\% ripe)"))
FULL = {"grid": "full", "rows": "fullp"}
MAC = {}


def put(name, val, fmt="{:.1f}"):
    name = "".join(("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")[int(c)]
                   if c.isdigit() else c for c in name)
    MAC[name] = val if isinstance(val, str) else fmt.format(val)


def cap(s):
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[^A-Za-z0-9]", s) if w)


def load(kind, ay):
    d = os.path.join(OUTD, f"r1_{kind}" if ay == "base" else f"r1_{kind}_{ay}")
    D = defaultdict(dict)
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        D[(r["tag"], r["passname"], r["seed"])][r["planner"]] = r
    if ay == "base":                                   # temel modelde OR-Tools: onceki kosumun kayitlari
        for pl in ("ortools1", "ortools10"):
            for f in glob.glob(os.path.join(OUTD, "hgrid" if kind == "grid" else "harvest", f"*__{pl}.json")):
                r = json.load(open(f))
                key = (r["tag"], r["passname"], r["seed"])
                if key in D:
                    D[key][pl] = r
    return D


def cmp(D, A, B, scope=None, tags=None):
    """Kumelenmis karsilastirma: dT, dOlgun [yp], dKesinlik [yp], dOlgun/saat [%]; kazanma sayisi."""
    cl, win, n = defaultdict(list), 0, 0
    for (tag, ps, sd), v in D.items():
        if A not in v or B not in v or (scope and ps != scope) or (tags and tag not in tags):
            continue
        a, b = v[A], v[B]
        assert a["ripe_total"] == b["ripe_total"], (tag, ps, sd, A, B)
        cl[(tag, ps)].append((100 * (a["mission_s"] / b["mission_s"] - 1), 100 * (a["recall"] - b["recall"]),
                              100 * (a["precision"] - b["precision"]),
                              100 * ((a["picked"] / a["mission_s"]) / (b["picked"] / b["mission_s"]) - 1)))
        win += a["mission_s"] < b["mission_s"]
        n += 1
    if not cl:
        return None
    V = np.array([np.mean(x, axis=0) for _, x in sorted(cl.items())])
    g = len(V)
    out = dict(win=win, n=n, g=g)
    for j, key in enumerate(("t", "r", "p", "h")):
        m = float(V[:, j].mean())
        h = float(student_t.ppf(0.975, g - 1) * np.std(V[:, j], ddof=1) / np.sqrt(g)) if g > 1 else float("nan")
        out[key] = (m, m - h, m + h)
    return out


def _z(x, d):
    return 0.0 if abs(x) < 0.5 * 10 ** (-d) else x          # -0.0 yazilmasin


def ci(c, key="t", d=1):
    m, lo, hi = (_z(x, d) for x in c[key])
    return f"{m:+.{d}f}\\,[{lo:+.{d}f},\\,{hi:+.{d}f}]"


def mean(D, a, f="mission_s", tags=None, scope=None):
    dflt = 0.0 if f in ("wait_conf", "wait_bay") else None     # eski kayitlarda (etkilesimsiz model) bekleme alani yok
    v = [x[a].get(f, dflt) if dflt is not None else x[a][f]
         for (tg, ps, _), x in D.items() if a in x and (not tags or tg in tags) and (not scope or ps == scope)]
    return float(np.mean(v)) if v else float("nan")


def iyi_kotu(vals, lower_better=True):
    """Satir icin iyi/kotu isaretleri (\\iyi, \\kotu)."""
    ok = [v for v in vals if v is not None and math.isfinite(v)]
    best, worst = (min(ok), max(ok)) if lower_better else (max(ok), min(ok))
    return best, worst


def fmt_cell(v, best, worst, f="{:.2f}"):
    s = f.format(v)
    if abs(v - best) < 1e-12:
        return "\\iyi{" + s + "}"
    if abs(v - worst) < 1e-12:
        return "\\kotu{" + s + "}"
    return s


# ---------------------------------------------------------------- tablolar
def tab_grid_orchards():
    """Kare dikim, tam model: bahce ve gecis basina ortalama gorev suresi [h]."""
    D = load("grid", "full")
    arms = (M, "kdsteal", "kd", "ortools1", "greedy", "rowblock", "rowblock_r", "rowblock_rr")
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr}", r"\toprule",
         r"orchard & PSB-MT/R & k-d+TO & k-d & OR-Tools & greedy & row bands & fixed bands & rebanding \\",
         r" & & & & 1\,s & & (static) & + replan. & \\", r"\midrule"]
    for ps, plab in PASS:
        L.append(r"\multicolumn{9}{l}{\emph{" + plab + r": mission time [h], mean over 5 seeds}} \\")
        for tag, tlab in GRID_TAGS:
            ks = sorted({v[M]["k"] for (tg, p_, _), v in D.items() if tg == tag and p_ == ps and M in v})
            kl = f"$k={ks[0]}$" if len(ks) == 1 else f"$k={ks[0]}$--${ks[-1]}$"
            vals = [mean(D, a, tags=(tag,), scope=ps) / 3600 for a in arms]
            b, w = iyi_kotu([round(x, 2) for x in vals])
            L.append(f"{tlab} ({kl}) & " + " & ".join(fmt_cell(round(x, 2), b, w) for x in vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(L)


def tab_pooled():
    """Havuzlanmis karsilastirma: iki aile x (etkilesimsiz, tam model)."""
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr}", r"\toprule",
         r"baseline & $\Delta T$ [\%] & $\Delta$ ripe [pp] & $\Delta$ precision [pp] & $\Delta$ ripe/h [\%] & faster \\",
         r"\midrule"]
    blocks = (("grid", "base", "Grid-planted orchards, no interactions (10 orchard--pass groups, 50 runs)"),
              ("grid", "full", "Grid-planted orchards, full model (10 groups, 50 runs)"),
              ("rows", "base", "Tall Spindle orchards, no interactions (8 groups, 40 runs)"),
              ("rows", "fullp", "Tall Spindle orchards, full model (8 groups, 40 runs)"))
    for kind, ay, head in blocks:
        D = load(kind, ay)
        L.append(r"\multicolumn{6}{l}{\emph{" + head + r"}} \\")
        rivals = ("rowblock", "rowblock_r", "rowblock_rr") + (("kdsteal",) if kind == "grid" else ()) + \
                 ("greedy", "ortools1", "psb")
        for b in rivals:
            c = cmp(D, M, b)
            if c is None:
                continue
            tcell = ci(c)
            L.append(f"{NAME[b]} & ${tcell}$ & ${ci(c, 'r')}$ & ${ci(c, 'p', 2)}$ & ${ci(c, 'h')}$ & {c['win']}/{c['n']} \\\\")
            fam = "Grid" if kind == "grid" else "Rows"
            mod = "Base" if ay == "base" else "Full"
            for key, suf in (("t", "Time"), ("r", "Ripe"), ("h", "Thr")):
                put(f"Rv{fam}{mod}{cap(b)}{suf}", ci(c, key))
                put(f"Rv{fam}{mod}{cap(b)}{suf}Mean", c[key][0], "{:+.1f}")
                put(f"Rv{fam}{mod}{cap(b)}{suf}Abs", abs(c[key][0]), "{:.1f}")
            put(f"Rv{fam}{mod}{cap(b)}Win", f"{c['win']}/{c['n']}")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular*}")
    return "\n".join(L)


def tab_decomp():
    """2x2: planlayici x yeniden planlama, tam model."""
    rows = ((("rowblock", "psb_b+static"), "PSB-MT/R vs.\\ row bands, both without replanning"),
            (("rowblock_rr", M), "PSB-MT/R vs.\\ rebanding, both replanning at every return"),
            (("rowblock_r", M), "PSB-MT/R vs.\\ fixed bands + replanning"),
            (("psb_b+static", M), "PSB-MT/R with vs.\\ without replanning"),
            (("rowblock", "rowblock_rr"), "rebanding vs.\\ static row bands"))
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{grid-planted (50 runs)} & \multicolumn{2}{c}{Tall Spindle (40 runs)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"comparison & $\Delta T$ [\%] & $\Delta$ ripe [pp] & $\Delta T$ [\%] & $\Delta$ ripe [pp] \\",
         r"\midrule"]
    for ay_g, ay_r, head, tag in (("base", "base", "no interactions", "Base"), ("full", "fullp", "full model", "Full")):
        Dg, Dr = load("grid", ay_g), load("rows", ay_r)
        L.append(r"\multicolumn{5}{l}{\emph{" + head + r"}} \\")
        for (b, a), lab in rows:
            cg, cr = cmp(Dg, a, b), cmp(Dr, a, b)
            L.append(f"{lab} & ${ci(cg)}$ & ${ci(cg, 'r')}$ & ${ci(cr)}$ & ${ci(cr, 'r')}$ \\\\")
            nm = cap(f"{a} vs {b}")
            put(f"RvDec{tag}Grid{nm}", ci(cg))
            put(f"RvDec{tag}Rows{nm}", ci(cr))
            put(f"RvDec{tag}Grid{nm}Ripe", ci(cg, "r"))
            put(f"RvDec{tag}Rows{nm}Ripe", ci(cr, "r"))
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular*}")
    return "\n".join(L)


def tab_sens():
    """Duyarlilik: centikli blok, ilk gecis, tam model, 3 tohum."""
    D = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(os.path.join(OUTD, "r1_sens_grid", "*.json")):
        r = json.load(open(f))
        D[r["setting"]][r["planner"]][r["seed"]] = r
    riv = ("kdsteal", "kd", "greedy", "rowblock", "rowblock_rr")
    lab = {"base": "full model (baseline)", "T_PICK=3.6": "time per attempt $=3.6$\\,s", "T_PICK=7.3": "time per attempt $=7.3$\\,s", "T_PICK=22": "22\\,s per attempt, fleet resized ($k=21$)",
           "M_DRONES=2": "number of drones $=2$", "M_DRONES=6": "number of drones $=6$", "Q=1500": "$Q=1500$ fruit",
           "Q=3000": "$Q=3000$ fruit", "SIG_PRIOR=0.3": "prior estimate $\\sigma=0.3$", "SIG_PRIOR=0.9": "prior estimate $\\sigma=0.9$",
           "V_PLAT=50": "platform speed $=0.5$\\,m/s", "V_PLAT=200": "platform speed $=2.0$\\,m/s",
           "T_BIN=60": "bin exchange $=60$\\,s", "T_BIN=300": "bin exchange $=300$\\,s", "REC=0.82": "detection recall $=0.82$",
           "REC=0.97": "detection recall $=0.97$", "MU_FRUIT=150": "mean fruit count $\\mu=150$", "MU_FRUIT=450": "mean fruit count $\\mu=450$",
           "SIGMA=10": "position noise $\\sigma=0.10$\\,m", "SIGMA=60": "position noise $\\sigma=0.60$\\,m",
           "A_U=350": "planting spacing $=3.5$\\,m", "A_U=500": "planting spacing $=5.0$\\,m",
           "D_SEP=400": "separation distance $=4$\\,m", "D_SEP=1200": "separation distance $=12$\\,m",
           "PICK_CV=0.25": "attempt-time CV $=0.25$", "PICK_CV=1": "attempt-time CV $=1.0$",
           "PICK_TREE_SD=0.15": "tree factor $\\sigma=0.15$", "PICK_TREE_SD=0.6": "tree factor $\\sigma=0.6$",
           "BAYS_PER=4": "one bin bay per 4 platforms", "BAYS_PER=16": "one bin bay per 16 platforms"}
    order = ["base", "A_U=350", "A_U=500", "MU_FRUIT=150", "MU_FRUIT=450", "M_DRONES=2", "M_DRONES=6", "Q=1500", "Q=3000",
             "REC=0.82", "REC=0.97", "SIGMA=10", "SIGMA=60", "SIG_PRIOR=0.3", "SIG_PRIOR=0.9", "T_BIN=300", "T_BIN=60",
             "T_PICK=3.6", "T_PICK=7.3", "T_PICK=22", "V_PLAT=200", "V_PLAT=50", "D_SEP=400", "D_SEP=1200", "PICK_CV=0.25", "PICK_CV=1",
             "PICK_TREE_SD=0.15", "PICK_TREE_SD=0.6", "BAYS_PER=4"]
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr}", r"\toprule",
         r" & PSB-MT/R & \multicolumn{5}{c}{$\Delta$ mission time relative to PSB-MT/R [\%]} \\",
         r"\cmidrule(lr){3-7}",
         r"setting & mission [h] & k-d+TO & k-d & greedy & row bands & rebanding \\", r"\midrule"]
    allv = defaultdict(list)
    for s in order:
        m = {a: np.mean([D[s][a][sd]["mission_s"] for sd in (1, 2, 3)]) for a in (M,) + riv}
        rel = [100 * (m[a] / m[M] - 1) for a in riv]
        for a, x in zip(riv, rel):
            allv[a].append(x)
        b, w = min(rel), max(rel)
        cells = []
        for x in rel:
            s_ = f"{x:+.1f}"
            cells.append("\\iyi{" + s_ + "}" if x == b else ("\\kotu{" + s_ + "}" if x == w else s_))
        L.append(f"{lab[s]} & {m[M] / 3600:.2f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    for a in riv:
        put(f"RvSensMin{cap(a)}", min(allv[a]), "{:+.1f}")
        put(f"RvSensMax{cap(a)}", max(allv[a]), "{:+.1f}")
        put(f"RvSensPos{cap(a)}", f"{sum(x > 0 for x in allv[a])}/{len(allv[a])}")
    put("RvSensN", f"{len(order)}")
    return "\n".join(L)


def tab_slow():
    """Sinir kosulu: saha olceginde toplama verimi (deneme basina 22 s), tam model, sinama kumesi."""
    rows = (("rowblock_rr", "rebanding"), ("rowblock_r", "fixed bands + replanning"), ("kdsteal", "k-d+TO"),
            ("rowblock", "row bands (static)"), ("greedy", "greedy"), ("psb", "trip-level assignment"))
    cond = (("grid", "slow", "Gs"), ("grid", "slowk", "Gk"), ("rows", "slow", "Rs"), ("rows", "slowk", "Rk"))
    DD = {c: load(c[0], c[1]) for c in cond}
    L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{grid-planted (50 runs)} & \multicolumn{2}{c}{Tall Spindle (40 runs)} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r" & same fleet & fleet resized & same fleet & fleet resized \\", r"\midrule"]
    ks = []
    hs = []
    for c in cond:
        D = DD[c]
        ks.append(f"{mean(D, M, 'k'):.0f}")
        hs.append(f"{mean(D, M) / 3600:.2f}")
        put(f"RvSlow{c[2]}K", mean(D, M, "k"), "{:.0f}")
        put(f"RvSlow{c[2]}H", mean(D, M) / 3600, "{:.2f}")
        put(f"RvSlow{c[2]}Wait", mean(D, M, "wait_conf") / 3600, "{:.1f}")
        for b in ("rowblock_rr", "kdsteal", "rowblock_r"):
            if b in next(iter(D.values())):
                put(f"RvSlow{c[2]}{cap(b)}Wait", mean(D, b, "wait_conf") / 3600, "{:.1f}")
    L.append(r"mean fleet size $k$ & " + " & ".join(ks) + r" \\")
    L.append(r"PSB-MT/R mission time [h] & " + " & ".join(hs) + r" \\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{5}{l}{\emph{$\Delta T$ of PSB-MT/R relative to each baseline [\%] (95\% CI)}} \\")
    for b, lab in rows:
        cells = []
        for c in cond:
            D = DD[c]
            cc = cmp(D, M, b) if any(b in v for v in D.values()) else None
            if cc is None:
                cells.append("--")
                continue
            put(f"RvSlow{c[2]}{cap(b)}Time", ci(cc))
            put(f"RvSlow{c[2]}{cap(b)}Win", f"{cc['win']}/{cc['n']}")
            t = ci(cc)
            cells.append(f"${t}$")
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(L)


def esm_rows():
    """Ek materyal Tablo S2: Tall Spindle, tam model, senaryo basina."""
    D = load("rows", "fullp")
    arms = (M, "psb_b+static", "psb", "ortools1", "greedy", "rowblock", "rowblock_r", "rowblock_rr")
    L = []
    for ps, plab in PASS:
        for tag, tlab in ROW_TAGS:
            sub = {k_: v for k_, v in D.items() if k_[0] == tag and k_[1] == ps and M in v}
            if not sub:
                continue
            k = next(iter(sub.values()))[M]["k"]
            nt = next(iter(sub.values()))[M]["n_trees"]
            L.append(r"\multicolumn{5}{l}{\emph{" + f"{tlab}, {plab}, $k={k}$ platforms, {nt} trees" + r"}} \\")
            mm = {a: np.mean([v[a]["mission_s"] for v in sub.values()]) / 3600 for a in arms}
            rel = {a: 100 * (mm[a] / mm[M] - 1) for a in arms}
            hv = {a: 100 * np.mean([v[a]["recall"] for v in sub.values()]) for a in arms}
            wc = {a: np.mean([v[a].get("wait_conf", 0.0) for v in sub.values()]) / 3600 for a in arms}
            bm, wm = iyi_kotu([round(mm[a], 2) for a in arms])
            bh, wh = iyi_kotu([round(hv[a], 1) for a in arms], lower_better=False)
            for a in arms:
                L.append(f"{NAME[a]} & {fmt_cell(round(mm[a], 2), bm, wm)} & {rel[a]:+.1f} & "
                         f"{fmt_cell(round(hv[a], 1), bh, wh, '{:.1f}')} & {wc[a]:.2f} \\\\")
            L.append(r"\midrule")
    if L:
        L.pop()
    return "\n".join(L)


# ---------------------------------------------------------------- metin sayilari
def text_numbers():
    for kind, fam in (("grid", "Grid"), ("rows", "Rows")):
        for ay, mod in (("base", "Base"), (FULL[kind], "Full"), ("sep", "Sep"), ("var", "Var"), ("bay", "Bay")) + \
                       ((("prox", "Prox"), ("full", "Lock"), ("sep", "LockOnly")) if kind == "rows" else ()):
            D = load(kind, ay)
            for a in (M, "psb", "rowblock", "rowblock_r", "rowblock_rr", "kdsteal", "kd", "greedy", "ortools1", "psb_b+static"):
                v = mean(D, a)
                if math.isfinite(v):
                    put(f"Rv{fam}{mod}{cap(a)}H", v / 3600, "{:.2f}")
                    put(f"Rv{fam}{mod}{cap(a)}Wait", mean(D, a, "wait_conf") / 3600, "{:.2f}")
            if mod in ("Sep", "Var", "Bay", "Prox", "Lock", "LockOnly"):
                for b in ("rowblock", "rowblock_r", "rowblock_rr", "psb", "ortools1", "kdsteal", "greedy"):
                    c = cmp(D, M, b)
                    if c:
                        put(f"Rv{fam}{mod}{cap(b)}Time", ci(c))
                        put(f"Rv{fam}{mod}{cap(b)}Win", f"{c['win']}/{c['n']}")
            if mod == "Full":
                for ps, pn in (("pass1", "First"), ("sparse", "Sparse")):
                    c = cmp(D, M, "rowblock_rr", scope=ps)
                    put(f"Rv{fam}Full{pn}RowblockRrTimeMean", c["t"][0], "{:+.1f}")
                for b in ("psb_c", "psb_cs"):
                    c = cmp(D, M, b)
                    if c:
                        put(f"Rv{fam}Full{cap(b)}Time", ci(c))
                        put(f"Rv{fam}Full{cap(b)}Win", f"{c['win']}/{c['n']}")
                tags = GRID_TAGS if kind == "grid" else ROW_TAGS
                byo = [float(np.mean([100 * (v[M]["mission_s"] / v["rowblock_rr"]["mission_s"] - 1)
                                      for k_, v in D.items() if k_[0] == t and M in v and "rowblock_rr" in v])) for t, _ in tags]
                put(f"Rv{fam}FullByOrchMin", min(byo), "{:+.1f}")
                put(f"Rv{fam}FullByOrchMax", max(byo), "{:+.1f}")
                put(f"Rv{fam}FullWaitRatio", mean(D, M, "wait_conf") / mean(D, "rowblock_rr", "wait_conf"), "{:.2f}")
    # eksen (kare dikim, temel model)
    D = load("grid", "base")
    c = cmp(D, "psb_b@axis0", M)
    put("RvAxisZero", ci(c))
    put("RvAxisZeroMean", c["t"][0], "{:+.1f}")
    put("RvAxisZeroAbs", abs(c["t"][0]), "{:.1f}")
    put("RvAxisZeroMax", max(100 * (v["psb_b@axis0"]["mission_s"] / v[M]["mission_s"] - 1) for v in D.values()
                             if M in v and "psb_b@axis0" in v), "{:+.1f}")
    # OR-Tools 10 s (Tall Spindle, temel model, iki 1 ha bahce)
    D = load("rows", "base")
    c = cmp(D, M, "ortools10")
    if c:
        put("RvRowsOrtoolsTenTime", ci(c))
        put("RvRowsOrtoolsTenWin", f"{c['win']}/{c['n']}")
    # gecikme
    lat = defaultdict(list)
    for (tag, ps, sd), v in D.items():
        for L_ in (60, 300, 900):
            a = f"psb_b+d{L_}"
            if a in v and M in v:
                lat[(tag, L_)].append(100 * (v[a]["mission_s"] / v[M]["mission_s"] - 1))
    for (tag, L_), x in lat.items():
        put(f"RvLat{cap(tag)}{L_}", float(np.mean(x)), "{:+.1f}")
    for L_ in (60, 300, 900):
        allx = [y for (t, l), x in lat.items() if l == L_ for y in x]
        if allx:
            put(f"RvLatMax{L_}", max(float(np.mean(x)) for (t, l), x in lat.items() if l == L_), "{:+.1f}")
    rr = [v[M] for v in D.values() if M in v]
    put("RvReplanGapMin", float(np.median([r["mission_s"] / max(r["plans"], 1) / 60 for r in rr])), "{:.1f}")
    for tg, _ in ROW_TAGS:
        x = [v[M]["mission_s"] / max(v[M]["plans"], 1) / 60 for (t, _p, _s), v in D.items() if t == tg and M in v]
        put(f"RvReplanGap{cap(tg)}", float(np.median(x)), "{:.1f}")
    if lat:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for tg, tlab in ROW_TAGS:
            xs = sorted(l for (t, l) in lat if t == tg)
            if xs:
                ax.plot([0] + xs, [0] + [np.mean(lat[(tg, l)]) for l in xs], "o-", label=tlab.replace("\\,", " "))
        ax.set_xlabel("planning latency per replan [s]")
        ax.set_ylabel("mission time increase [%]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        os.makedirs(os.path.join(PAPER, "figs"), exist_ok=True)
        fig.savefig(os.path.join(PAPER, "figs", "fig_latency.pdf"))
    # plan suresi (bos makinede ayri olcum)
    tf = os.path.join(OUTD, "r1_timing.json")
    if os.path.exists(tf):
        T = json.load(open(tf))
        for k_, v in T.items():
            put(f"RvPlanMs{cap(k_)}", v, "{:.0f}")
    lb = os.path.join(OUTD, "r1_lb.json")
    if os.path.exists(lb):
        for k_, v in json.load(open(lb)).items():
            put(f"RvLb{cap(k_)}", v, "{:.2f}" if isinstance(v, float) else "{}")
    # filo ve agac sayilari, devralma (tam model)
    for kind, fam in (("grid", "Grid"), ("rows", "Rows")):
        D = load(kind, FULL[kind])
        kk = [v[M]["k"] for v in D.values() if M in v]
        nt = [v[M]["n_trees"] for v in D.values() if M in v]
        put(f"Rv{fam}KMin", min(kk), "{}")
        put(f"Rv{fam}KMax", max(kk), "{}")
        put(f"Rv{fam}TreesMin", min(nt), "{}")
        put(f"Rv{fam}TreesMax", max(nt), "{}")
    D = load("grid", "full")
    c = cmp(D, "kdsteal", "kd")
    put("RvTakeover", ci(c))
    put("RvTakeoverAbs", abs(c["t"][0]), "{:.1f}")
    put("RvTakeoverWin", f"{c['win']}/{c['n']}")
    # gecerli kosum sayilari
    put("RvGridRuns", f"{sum(M in v for v in load('grid', 'full').values())}")
    put("RvRowsRuns", f"{sum(M in v for v in load('rows', 'fullp').values())}")


def fill(path, blocks):
    if not os.path.exists(path):                       # no manuscript: write each block to its own file
        os.makedirs(PAPER, exist_ok=True)
        for name, body in blocks.items():
            open(os.path.join(PAPER, f"r1_{name}.tex"), "w", encoding="utf-8").write(body + "\n")
        return
    s = open(path, encoding="utf-8").read()
    for name, body in blocks.items():
        pat = re.compile(r"(% <<R1:" + re.escape(name) + r">>\n).*?(% <<R1-END:" + re.escape(name) + r">>)", re.S)
        assert len(pat.findall(s)) == 1, (path, name)
        s = pat.sub(lambda m_: m_.group(1) + body + "\n" + m_.group(2), s)
    open(path, "w", encoding="utf-8").write(s)


def main():
    blocks = dict(tab_grid_orchards=tab_grid_orchards(), tab_pooled=tab_pooled(), tab_decomp=tab_decomp(),
                  tab_sens=tab_sens(), tab_slow=tab_slow())
    text_numbers()
    macros = "% generated by experiments/r1_numbers.py; do not edit by hand\n" + \
             "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MAC.items()))
    blocks["macros"] = macros
    if "--yaz" in sys.argv:
        fill(os.path.join(PAPER, "main.tex"), blocks)
        fill(os.path.join(PAPER, "supplementary.tex"), dict(esm_rows=esm_rows()))
        print(len(MAC), "makro; tablolar yazildi")
    else:
        for k, v in blocks.items():
            print(f"===== {k}\n{v}\n")
        print("===== esm_rows\n" + esm_rows())


if __name__ == "__main__":
    main()
