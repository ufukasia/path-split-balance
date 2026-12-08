# -*- coding: utf-8 -*-
"""R1 on testi 2: model genisletmeleri (degisken hasat suresi, calisma alani ayrimi / aralik kilidi,
istasyon kuyrugu). Beklentiler sonuclara bakilmadan ONCE yazildi:

 K1 gerileme: butun genisletmeler kapaliyken eski kayitlar birebir (sayaclar; gorev - ilk plan < 1 s).
 K2 OR-Tools (yeni ortam, 1 s sinir, zamana bagli): gorev suresi eski kayittan en cok %3 sapar.
 H1 yalniz PICK_CV=0.5: toplam hizmet suresi tabana gore +-%1.5 (ortalama korunur; durak basina ~100+ deneme).
 H2 yalniz PICK_TREE_SD=0.3: toplam hizmet suresi +-%5 (ortalamasi 1 olan carpan).
 H3 yalniz DRONE_SPLIT: toplama suresi artar (4 drone'un en yavasi belirler); hizmet suresi +%3..+%25.
 A1 D_SEP=0.01 m (izgara): hic bekleme yok, sonuc kapaliyla birebir.
 A2 D_SEP=8 m / ALLEY_LOCK: izde cakisan hizmet araligi 0; kapaliyken ayni olcutle cakisma > 0;
    bekleme suresi > 0; gorev suresi tabandan en cok %1 kisa olabilir (dinamik etkiler), tipik olarak uzar.
 B1 N_BAYS=k: hic bekleme yok, sonuc kapaliyla birebir.
 B2 N_BAYS=1 (statik sira bandi): kasa degisiminden cikislar en az T_BIN arayla; wait_bay > 0.
 S  duman: tam model (hepsi acik) butun kollarda cokmeden kosar, alanlar dolu, hasat payi tabandan +-1.5 puan.
Kosum: <venv_r1>/bin/python experiments/r1_pretest2.py

Ilk kosumdan sonra duzeltilen (TUTMAYAN) beklentiler; ayrinti akademik notta:
 - K1'de 'delay300' kolu cikarildi: ESKI kod da ayni girdiyle iki kosumda farkli sonuc veriyor
   (plan kuyrugu duvar saatine bagli); gerileme olcutu olamaz.
 - H1-H3'te "hasat sayisi tabanla birebir ayni" beklentisi yanlisti: cekilisler agaca degil sefer cikis
   sirasina bagli; sureler degisince sira ve dolayisiyla cekilisler degisir. Yerine hasat payi +-0.5 puan.
 - A2'de "kapaliyken cakisma > 0" statik sira bantlari icin her durumda dogru degil (bantlar ayrik
   araliklarda calisir). Yerine: kapaliyken cakisma varsa acikken bekleme > 0.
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
FULL = dict(PICK_CV=0.5, PICK_TREE_SD=0.3, DRONE_SPLIT=1)


def chk(name, ok, info=""):
    global bad
    bad += (not ok)
    print(f"{'GECTI ' if ok else 'KALDI '} {name} {info}", flush=True)


def grid(tag, ps, seed, pl, over=None, **kw):
    over = dict(over or {})
    bays = over.pop("BAYS_PER", None)
    poly, phi = HG.geometry(tag, seed)
    k = HG.fleet(HG.S.build(poly, phi, seed=seed, p=HG.params("pass1")), HG.params("pass1"))
    if bays:
        over["N_BAYS"] = k if bays == "k" else max(1, math.ceil(k / bays))
    p = HG.params(ps, **over)
    o = HG.S.build(poly, phi, seed=seed, p=p)
    t0 = time.perf_counter()
    st = HG.S.simulate(o, k, pl, seed=seed, p=p, **kw)
    st.update(k=k, n_trees=o["n_trees"], wall=time.perf_counter() - t0, _o=o, _p=p)
    return st


def rows(tag, ps, seed, pl, over=None, **kw):
    over = dict(over or {})
    bays = over.pop("BAYS_PER", None)
    k = HB.fleet(tag)
    if bays:
        over["N_BAYS"] = k if bays == "k" else max(1, math.ceil(k / bays))
    p = HB.params(ps, **over)
    poly, phi = HB.geometry(tag)
    o = HB.S.build(poly, phi, None, seed=seed, p=p)
    t0 = time.perf_counter()
    st = HB.S.simulate(o, k, pl, seed=seed, p=p, **kw)
    st.update(k=k, n_trees=o["n_trees"], wall=time.perf_counter() - t0, _o=o, _p=p)
    return st


def same(a, b):
    return all(a[f] == b[f] for f in INTS) and abs((a["mission_s"] - a["first_plan"]) - (b["mission_s"] - b["first_plan"])) < 1.0


def intervals(st):
    """Izden hizmet araliklari: (t0, t1, dugum, platform)."""
    out = []
    for j, trips in enumerate(st["trace"]):
        for pth in trips:
            for a, b in zip(pth[:-1], pth[1:]):
                if a[1] == b[1] and a[1] >= 0 and b[0] > a[0]:
                    out.append((a[0], b[0], a[1], j))
    return out


def overlaps(st, kind, dsep):
    iv = sorted(intervals(st))
    o = st["_o"]
    n = 0
    for i, (a0, a1, f, j) in enumerate(iv):
        for (b0, b1, g, jj) in iv[i + 1:]:
            if b0 >= a1 - 1e-6:
                break
            if jj == j:
                continue
            if kind == "izgara":
                n += float(np.hypot(*(o["trees"][f] - o["trees"][g]))) < dsep
            else:
                n += int(o["F"].A[f]) == int(o["F"].A[g])
    return n


if __name__ == "__main__":
    print("== K1) GERILEME (genisletmeler kapali) ==")
    for kind, fn, outdir, cases in (
            ("izgara", grid, HG.OUT, [(t, ps, s, pl) for t in ("rect1ha", "osm3ha") for ps in ("pass1", "sparse") for s in (2, 5)
                                      for pl in ("psb", "rowblock", "kd", "kdsteal", "greedy", "psb@axis0", "kdsteal@oracle")]),
            ("sira", rows, HB.OUT, [(t, ps, s, pl) for t in ("syn1ha", "osm3ha") for ps in ("pass1", "sparse") for s in (2, 5)
                                    for pl in ("psb", "rowblock", "static", "greedy")])):
        nb = 0
        for tag, ps, seed, pl in cases:
            ref = json.load(open(os.path.join(outdir, f"{tag}__{ps}__s{seed}__{pl.replace('@', '-')}.json")))
            ok = same(fn(tag, ps, seed, pl), ref)
            nb += not ok
            if not ok:
                print("   ayrisan:", kind, tag, ps, seed, pl)
        chk(f"K1 gerileme {kind}: {len(cases) - nb}/{len(cases)} eski kayitla ayni", nb == 0)
    print("== K2) OR-TOOLS (yeni ortam) ==")
    for kind, fn, outdir, tag in (("izgara", grid, HG.OUT, "rect1ha"), ("sira", rows, HB.OUT, "syn1ha")):
        for ps in ("pass1", "sparse"):
            ref = json.load(open(os.path.join(outdir, f"{tag}__{ps}__s1__ortools1.json")))
            st = fn(tag, ps, 1, "ortools1")
            d = 100 * (st["mission_s"] / ref["mission_s"] - 1)
            chk(f"K2 ortools1 {kind} {tag} {ps} s1", abs(d) < 3.0 and st["fallback"] == 0,
                f"gorev {st['mission_s'] / 3600:.3f} h (eski {ref['mission_s'] / 3600:.3f} h, {d:+.2f}%) plan={st['plans']} plan_sure={st['plan_time']:.1f}s wall={st['wall']:.1f}s")
    for kind, fn, tag, DYN, ON, OFFEPS in (("izgara", grid, "rect1ha", "psb", dict(D_SEP=800.0), dict(D_SEP=1.0)),
                                             ("sira", rows, "syn1ha", "psb", dict(ALLEY_LOCK=1), None)):
        print(f"== H) DEGISKEN HASAT SURESI ({kind}) ==")
        for ps in ("pass1", "sparse"):
            b = fn(tag, ps, 1, "rowblock")
            for nm, ov, lo, hi in (("H1 PICK_CV=0.5", dict(PICK_CV=0.5), -1.5, 1.5), ("H2 PICK_TREE_SD=0.3", dict(PICK_TREE_SD=0.3), -5.0, 5.0),
                                   ("H3 DRONE_SPLIT", dict(DRONE_SPLIT=1), 3.0, 25.0)):
                s = fn(tag, ps, 1, "rowblock", ov)
                d = 100 * (s["service_s"] / b["service_s"] - 1)
                chk(f"{nm} {kind} {ps}", lo <= d <= hi and abs(s["recall"] - b["recall"]) < 0.005,
                    f"hizmet {d:+.2f}% (beklenen {lo:+.1f}..{hi:+.1f}), gorev {100 * (s['mission_s'] / b['mission_s'] - 1):+.2f}%, hasat payi {100 * (s['recall'] - b['recall']):+.2f} puan")
        print(f"== A) CALISMA ALANI AYRIMI / ARALIK KILIDI ({kind}) ==")
        for ps in ("pass1", "sparse"):
            for pl in ("rowblock", DYN, "greedy"):
                off = fn(tag, ps, 1, pl, log=True)
                on = fn(tag, ps, 1, pl, ON, log=True)
                v_off, v_on = overlaps(off, kind, 800.0), overlaps(on, kind, 800.0)
                d = 100 * (on["mission_s"] / off["mission_s"] - 1)
                chk(f"A2 {kind} {ps} {pl}: acikken cakisma 0; kapaliyken cakisma varsa bekleme > 0; gorev >= -%1",
                    v_on == 0 and (v_off == 0 or on["wait_conf"] > 0) and d > -1.0,
                    f"cakisma kapali={v_off} acik={v_on}; bekleme={on['wait_conf'] / 3600:.3f} platform-saat ({on['n_conf']} durak); gorev {d:+.2f}%")
            if OFFEPS:
                chk(f"A1 {kind} {ps}: D_SEP=1 cm kapaliyla birebir", same(fn(tag, ps, 1, DYN, OFFEPS), fn(tag, ps, 1, DYN)))
        print(f"== B) ISTASYON KUYRUGU ({kind}) ==")
        for ps in ("pass1", "sparse"):
            off = fn(tag, ps, 1, DYN)
            chk(f"B1 {kind} {ps}: N_BAYS=k kapaliyla birebir", same(fn(tag, ps, 1, DYN, dict(BAYS_PER="k")), off))
            one = fn(tag, ps, 1, "rowblock", dict(N_BAYS=1), log=True)
            dep = sorted(pth[0][0] for trips in one["trace"] for pth in trips[1:])
            gap = float(np.min(np.diff(dep))) if len(dep) > 1 else float("inf")
            tb = one["_p"]["T_BIN"]
            b0 = fn(tag, ps, 1, "rowblock")
            chk(f"B2 {kind} {ps}: N_BAYS=1'de cikis araligi >= T_BIN, bekleme > 0", gap >= tb - 1e-6 and one["wait_bay"] > 0,
                f"en kisa aralik={gap:.1f}s (T_BIN={tb:.0f}s); bekleme={one['wait_bay'] / 3600:.3f} platform-saat; gorev {100 * (one['mission_s'] / b0['mission_s'] - 1):+.2f}% (k={one['k']})")
        print(f"== S) TAM MODEL DUMAN ({kind}) ==")
        arms = ("rowblock", "rowblock_r", "rowblock_rr", "psb_static" if kind == "izgara" else "static", "psb", "greedy") + \
               (("kd", "kdsteal") if kind == "izgara" else ())
        for ps in ("pass1", "sparse"):
            for pl in arms:
                b = fn(tag, ps, 1, pl)
                s = fn(tag, ps, 1, pl, dict(FULL, BAYS_PER=8, **ON), curve=True)
                full = all(isinstance(s[q], (int, float)) and not math.isnan(s[q]) for q in
                           ("picked", "mission_s", "recall", "precision", "trips", "plans", "wait_conf", "wait_bay", "service_s", "travel_s"))
                chk(f"S {kind} {ps} {pl}", full and abs(s["recall"] - b["recall"]) < 0.015 and s["curve_r"][-1] == s["picked"],
                    f"gorev {b['mission_s'] / 3600:.3f} -> {s['mission_s'] / 3600:.3f} h ({100 * (s['mission_s'] / b['mission_s'] - 1):+.1f}%); "
                    f"hasat {100 * b['recall']:.2f} -> {100 * s['recall']:.2f}%; cakisma bekl. {s['wait_conf'] / 3600:.2f}, kasa bekl. {s['wait_bay'] / 3600:.2f} platform-saat; wall={s['wall']:.1f}s")
    print(f"\nSONUC: {'TUM TESTLER GECTI' if not bad else str(bad) + ' TEST KALDI'}")
