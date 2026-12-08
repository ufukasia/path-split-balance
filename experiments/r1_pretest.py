# -*- coding: utf-8 -*-
"""R1 (ret sonrasi duzeltme) on testi: gerileme kapisi + yeni kollarin duman testi.

1) Gerileme: eski planlayicilar, kayitli out/hgrid ve out/harvest sonuclarini yeniden uretmeli
   (tam sayi sayaclar birebir; gorev suresi - ilk plan suresi ~ayni).
2) Duman: yeni kollar (psb_static, rowblock_r, rowblock_rr) cokmeden kosar, alanlar dolu.
3) Sinir durumlari: rowblock_r'nin ILK plani statik rowblock planiyla birebir ayni;
   curve=True sonucu degistirmez.
   (Ilk yazilan beklenti "k=1'de rowblock_r == rowblock_rr" TUTMADI ve yanlis kuruldugu
   icin birakildi: rowblock_rr her donuste KALAN agaclarin yilan sirasini bastan cikarir,
   rowblock_r sabit sirayi surdurur; k=1'de gorev suresi ~%1 ayrisir. Bkz. akademik not.)
Kosum: python experiments/r1_pretest.py
"""
from __future__ import annotations
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, sys, time, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harvest_grid_bench as HG   # noqa: E402
import harvest_bench as HB        # noqa: E402

INTS = ("picked", "unripe_picked", "trips", "partial", "plans", "k", "n_trees")
bad = 0


def chk(name, ok, info=""):
    global bad
    bad += (not ok)
    print(f"{'GECTI ' if ok else 'KALDI '} {name} {info}", flush=True)


def grid(tag, ps, seed, pl, k=None, **kw):
    p = HG.params(ps)
    poly, phi = HG.geometry(tag, seed)
    o = HG.S.build(poly, phi, seed=seed, p=p)
    o1 = HG.S.build(poly, phi, seed=seed, p=HG.params("pass1"))
    kk = k or HG.fleet(o1, HG.params("pass1"))
    t0 = time.perf_counter()
    st = HG.S.simulate(o, kk, pl, seed=seed, p=p, **kw)
    st.update(k=kk, n_trees=o["n_trees"], wall=time.perf_counter() - t0)
    return st


def rows(tag, ps, seed, pl, k=None, **kw):
    p = HB.params(ps)
    poly, phi = HB.geometry(tag)
    o = HB.S.build(poly, phi, None, seed=seed, p=p)
    kk = k or HB.fleet(tag)
    t0 = time.perf_counter()
    st = HB.S.simulate(o, kk, pl, seed=seed, p=p, **kw)
    st.update(k=kk, n_trees=o["n_trees"], wall=time.perf_counter() - t0)
    return st


def gate(kind, fn, outdir, cases):
    for tag, ps, seed, pl in cases:
        ref = json.load(open(os.path.join(outdir, f"{tag}__{ps}__s{seed}__{pl.replace('@', '-')}.json")))
        st = fn(tag, ps, seed, pl)
        di = [f for f in INTS if st[f] != ref[f]]
        dm = (st["mission_s"] - st["first_plan"]) - (ref["mission_s"] - ref["first_plan"])
        chk(f"gerileme {kind} {tag} {ps} s{seed} {pl}", not di and abs(dm) < 1.0,
            f"fark_sayac={di} d_gorev={dm:+.4f}s ilk_plan={st['first_plan']:.3f}s (eski {ref['first_plan']:.3f}s) wall={st['wall']:.1f}s")


def smoke(kind, fn, tag, ps, seed):
    r = {pl: fn(tag, ps, seed, pl, curve=True) for pl in ARMS[kind]}
    for pl, st in r.items():
        full = all(k_ in st and st[k_] is not None and not (isinstance(st[k_], float) and math.isnan(st[k_]))
                   for k_ in ("picked", "mission_s", "recall", "precision", "trips", "plans", "curve_t", "curve_r"))
        cvok = (st["curve_r"][-1] == st["picked"] and all(np.diff(st["curve_t"]) >= 0)
                and st["curve_t"][-1] <= st["mission_s"] + 1e-6 and st["picked"] <= st["ripe_total"])
        print(f"   {kind} {tag} {ps} s{seed} {pl:12s} gorev={st['mission_s'] / 3600:6.3f} h  hasat={st['recall'] * 100:5.2f}%  "
              f"kesinlik={st['precision'] * 100:5.2f}%  sefer={st['trips']:4d} plan={st['plans']:4d} wall={st['wall']:.1f}s")
        chk(f"duman {kind} {tag} {ps} {pl}", full and cvok)
    S_, D_ = ARMS[kind][3], ARMS[kind][4]
    chk(f"beklenti {kind} {tag} {ps}: statik kollarda plan==1", r["rowblock"]["plans"] == 1 and r[S_]["plans"] == 1)
    chk(f"beklenti {kind} {tag} {ps}: yeniden planlamali kollarda plan>1",
        all(r[a]["plans"] > 1 for a in ("rowblock_r", "rowblock_rr", D_)))
    chk(f"beklenti {kind} {tag} {ps}: yeniden planlama hasat payini dusurmez (bant)",
        min(r["rowblock_r"]["recall"], r["rowblock_rr"]["recall"]) >= r["rowblock"]["recall"] - 0.002,
        f"{r['rowblock']['recall']:.4f} -> {r['rowblock_r']['recall']:.4f} / {r['rowblock_rr']['recall']:.4f}")
    chk(f"beklenti {kind} {tag} {ps}: yeniden planlama hasat payini dusurmez (PSB)",
        r[D_]["recall"] >= r[S_]["recall"] - 0.002, f"{r[S_]['recall']:.4f} -> {r[D_]['recall']:.4f}")
    chk(f"beklenti {kind} {tag} {ps}: yeniden planlamali kollarin hasat payi +-0.5 puan icinde",
        max(r[a]["recall"] for a in ("rowblock_r", "rowblock_rr", D_)) - min(r[a]["recall"] for a in ("rowblock_r", "rowblock_rr", D_)) < 0.005)
    chk(f"beklenti {kind} {tag} {ps}: kesinlik kollar arasinda +-0.5 puan",
        max(s["precision"] for s in r.values()) - min(s["precision"] for s in r.values()) < 0.005)
    return r


ARMS = dict(izgara=("rowblock", "rowblock_r", "rowblock_rr", "psb_static", "psb"),
            sira=("rowblock", "rowblock_r", "rowblock_rr", "static", "psb"))

if __name__ == "__main__":
    print("== 1) GERILEME KAPISI ==")
    gate("izgara", grid, HG.OUT, [(t, ps, s, pl) for t in ("rect1ha", "osm2ha") for ps in ("pass1", "sparse") for s in (1, 3)
                                    for pl in ("psb", "rowblock", "kd", "kdsteal", "greedy", "psb@axis0")])
    gate("sira", rows, HB.OUT, [(t, ps, s, pl) for t in ("syn1ha", "osm2ha") for ps in ("pass1", "sparse") for s in (1, 3)
                                  for pl in ("psb", "rowblock", "static", "greedy")])
    print("== 2) DUMAN + BEKLENTI ==")
    for ps in ("pass1", "sparse"):
        smoke("izgara", grid, "rect1ha", ps, 1)
        smoke("sira", rows, "syn1ha", ps, 1)
    print("== 3) SINIR DURUMLARI ==")
    def same(x, y):
        return all(len(u) == len(w) and all(np.array_equal(a_, b_) for a_, b_ in zip(u, w)) for u, w in zip(x, y))
    S = HG.S
    for tag, _ in HG.ORCH:
        for ps in HG.PASSES:
            for seed in (1, 2):
                p = HG.params(ps)
                poly, phi = HG.geometry(tag, seed)
                o = S.build(poly, phi, seed=seed, p=p)
                k = HG.fleet(S.build(poly, phi, seed=seed, p=HG.params("pass1")), HG.params("pass1"))
                est = o["est"]
                idx = np.where(est >= p["R_MIN"])[0]
                s_all, d_all = S.svc_est(est, p), S.dem_est(est, p)
                r0 = S.rowblock_trips(o["Fest"], idx, s_all, d_all, k, p["Q"])
                band, pos = S.band_of(o["Fest"], len(est), idx, s_all, k)
                chk(f"sinir izgara {tag} {ps} s{seed}: sabit bant ilk plani == statik sira bandi plani",
                    same(r0, S.band_trips(band, pos, idx, d_all, k, p["Q"])), f"k={k} hedef={len(idx)}/{len(est)}")
    S = HB.S
    for tag, _ in HB.ORCH:
        for ps in HB.PASSES:
            p = HB.params(ps)
            poly, phi = HB.geometry(tag)
            o = S.build(poly, phi, None, seed=1, p=p)
            k = HB.fleet(tag)
            est = o["est"]
            idx = np.where(est >= p["R_MIN"])[0]
            r0 = S.rowblock_plan(o["F"], idx, S.svc_est(est[idx], p), S.dem_est(est[idx], p), k, p)
            r0 = [[idx[np.asarray(t, int)] for t in tr] for tr in r0]
            band, pos = S.band_of(o["F"], idx, S.svc_est(est[idx], p), k)
            chk(f"sinir sira {tag} {ps}: sabit bant ilk plani == statik sira bandi plani",
                same(r0, S.band_trips(band, pos, idx, S.dem_est(est, p), k, p["Q"])), f"k={k} hedef={len(idx)}/{len(est)}")
    for kind, fn, tag in (("izgara", grid, "rect1ha"), ("sira", rows, "syn1ha")):
        D_ = ARMS[kind][4]
        a, b = fn(tag, "pass1", 2, D_), fn(tag, "pass1", 2, D_, curve=True)
        chk(f"sinir {kind}: curve=True sonucu degistirmez", all(a[f] == b[f] for f in INTS) and "curve_t" not in a)
    print(f"\nSONUC: {'TUM TESTLER GECTI' if not bad else str(bad) + ' TEST KALDI'}")
