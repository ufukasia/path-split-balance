# -*- coding: utf-8 -*-
"""(1) Bos makinede plan suresi olcumu (tek surec, tohum 1, tam model): out/r1_timing.json
(2) Tam aralik kilidinde alt sinir: LB = max(en uzun araligin hizmet isi, toplam hizmet / k), psb_b izinden
    (tohum 1-5, tum bahce-gecisler): out/r1_lb.json. Kullanim: r1_timing_lb.py"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import json, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r1_pretest2 as T, r1_factorial as RF   # noqa: E402

out = {}
for kind, fn, tags, ov in (("grid", T.grid, ("rect1ha", "osm1ha", "osm2ha", "osm3ha", "osm5ha"), dict(RF.VAR, D_SEP=800.0, BAYS_PER=8)),
                           ("rows", T.rows, ("syn1ha", "osm1ha", "osm2ha", "osm3ha"), dict(RF.VAR, ALLEY_SEP=800.0, BAYS_PER=8))):
    for pl in ("psb_b", "psb"):
        per = []
        for tag in tags:
            for ps in ("pass1", "sparse"):
                fn(tag, ps, 1, pl, dict(ov))                       # isinma (numba onbellegi)
                s = fn(tag, ps, 1, pl, dict(ov))
                per.append(1000 * s["plan_time"] / max(s["plans"], 1))
        out[f"{kind}_{pl}_med"] = float(np.median(per))
        out[f"{kind}_{pl}_max"] = float(np.max(per))
        print(kind, pl, "ms/plan ortanca", round(out[f"{kind}_{pl}_med"], 1), "en cok", round(out[f"{kind}_{pl}_max"], 1), flush=True)
json.dump(out, open(os.path.join(HERE, "out", "r1_timing.json"), "w"), indent=1)

lb, rat = {}, {}
ov = dict(RF.VAR, ALLEY_LOCK=1, BAYS_PER=8)
for tag in ("syn1ha", "osm1ha", "osm2ha", "osm3ha"):
    for ps in ("pass1", "sparse"):
        for sd in (1, 2, 3, 4, 5):
            s = T.rows(tag, ps, sd, "psb_b", dict(ov), log=True)
            F = s["_o"]["F"]
            W = {}
            for j in range(s["k"]):
                for pth in s["trace"][j]:
                    q = 1
                    while q + 1 < len(pth):
                        (t0, f0), (t1, f1) = pth[q], pth[q + 1]
                        if f0 >= 0 and f1 == f0:
                            a = int(F.A[f0])
                            W[a] = W.get(a, 0.0) + (t1 - t0)
                            q += 2
                        else:
                            q += 1
            L = max(max(W.values()), sum(W.values()) / s["k"]) / 3600
            lb.setdefault(tag, []).append(L)
            rec = json.load(open(os.path.join(HERE, "out", "r1_rows_full", f"{tag}__{ps}__s{sd}__rowblock.json")))
            rat.setdefault(tag, []).append(rec["mission_s"] / 3600 / L)
            rat.setdefault("psbb_" + tag, []).append(s["mission_s"] / 3600 / L)
res = {}
for tag in lb:
    res[f"{tag}_lb"] = float(np.mean(lb[tag]))
    res[f"{tag}_ratio_rowblock"] = float(np.mean(rat[tag]))
    res[f"{tag}_ratio_psbb"] = float(np.mean(rat["psbb_" + tag]))
    print(tag, "LB ort", round(res[f"{tag}_lb"], 2), "h; statik sira bantlari / LB", round(res[f"{tag}_ratio_rowblock"], 3),
          "; psb_b / LB", round(res[f"{tag}_ratio_psbb"], 3))
res["ratio_rowblock_max"] = max(res[f"{t}_ratio_rowblock"] for t in lb)
res["ratio_rowblock_min"] = min(res[f"{t}_ratio_rowblock"] for t in lb)
res["ratio_psbb_max"] = max(res[f"{t}_ratio_psbb"] for t in lb)
res["ratio_psbb_min"] = min(res[f"{t}_ratio_psbb"] for t in lb)
json.dump(res, open(os.path.join(HERE, "out", "r1_lb.json"), "w"), indent=1)
