# -*- coding: utf-8 -*-
"""R1 duyarlilik analizi (kare dikim, centikli blok, ilk gecis, tohum 1-3): TAM model (8 m yakinlik +
degisken hasat suresi + 8 platforma 1 kasa noktasi) taban alinir, her seferinde tek parametre degistirilir.
Dondurulmus yontem psb_b ve rakipler. Cikti: out/r1_sens_grid/<ayar>__s<tohum>__<kol>.json
Kullanim: r1_sens.py [--workers 6] | --ozet"""
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import argparse, glob, json, math, sys, time, traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harvest_grid_bench as HG   # noqa: E402
import r1_factorial as RF         # noqa: E402
OUT = os.path.join(HERE, "out", "r1_sens_grid")
ARMS = ("psb_b", "psb", "kdsteal", "kd", "greedy", "rowblock", "rowblock_r", "rowblock_rr")
SEEDS = (1, 2, 3)
BASE = dict(RF.VAR, D_SEP=800.0)
SENS = dict(HG.SENS, D_SEP=(400.0, 1200.0), PICK_CV=(0.25, 1.0), PICK_TREE_SD=(0.15, 0.6), BAYS_PER=(4, 16))
# saha olcegi: 4 kollu hasat makinelerinde olculen ~0.18 meyve/s makine verimi (Williams 2019; Li 2023) -> 4 drone x 22 s
SENS["T_PICK"] = tuple(HG.SENS["T_PICK"]) + (22.0,)


def run(job):
    setting, prm, val, seed, pl = job
    path = os.path.join(OUT, f"{setting}__s{seed}__{pl}.json")
    if os.path.exists(path):
        return path, "hazir"
    over, per = dict(BASE), 8
    if prm == "BAYS_PER":
        per = val
    elif prm is not None:
        over[prm] = val
    poly, phi = HG.geometry("rect1ha", seed)
    p1 = HG.params("pass1", **over)
    k = HG.fleet(HG.S.build(poly, phi, seed=seed, p=p1), p1)
    p = HG.params("pass1", **over, N_BAYS=max(1, math.ceil(k / per)))
    o = HG.S.build(poly, phi, seed=seed, p=p)
    t0 = time.perf_counter()
    st = HG.S.simulate(o, k, pl, seed=seed, p=p)
    st.update(setting=setting, seed=seed, planner=pl, k=k, n_bays=int(p["N_BAYS"]), wall=time.perf_counter() - t0)
    with open(path + ".tmp", "w") as f:
        json.dump(st, f)
    os.replace(path + ".tmp", path)
    return path, f"ok gorev={st['mission_s'] / 3600:.2f} h k={k}"


def _safe(job):
    try:
        return run(job)
    except Exception:
        return str(job), "HATA " + traceback.format_exc()[-1200:]


def ozet():
    D = defaultdict(lambda: defaultdict(dict))
    for f in glob.glob(os.path.join(OUT, "*.json")):
        r = json.load(open(f))
        D[r["setting"]][r["planner"]][r["seed"]] = r
    sets = ["base"] + sorted(s for s in D if s != "base")
    riv = [a for a in ARMS if a != "psb_b"]
    print(f"{'ayar':22s} {'psb_b[h]':>8s} " + " ".join(f"{a:>11s}" for a in riv) + "   (kol/psb_b - 1 [%], 3 tohum ortalamasi)")
    wins = defaultdict(int)
    for s in sets:
        m = {a: np.mean([D[s][a][sd]["mission_s"] for sd in SEEDS]) for a in ARMS}
        rec = {a: 100 * np.mean([D[s][a][sd]["recall"] for sd in SEEDS]) for a in ARMS}
        for a in riv:
            wins[a] += m[a] > m["psb_b"]
        print(f"{s:22s} {m['psb_b'] / 3600:8.2f} " + " ".join(f"{100 * (m[a] / m['psb_b'] - 1):+11.1f}" for a in riv)
              + f"   hasat psb_b {rec['psb_b']:.1f} rr {rec['rowblock_rr']:.1f}")
    print(f"psb_b'nin hizli oldugu ayar sayisi (/{len(sets)}): " + ", ".join(f"{a} {wins[a]}" for a in riv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--ozet", action="store_true")
    a = ap.parse_args()
    if a.ozet:
        return ozet()
    if json.load(open(RF.FREEZE))["sha1"] != RF.code_sha():
        sys.exit("DONDURMA UYUSMUYOR")
    os.makedirs(OUT, exist_ok=True)
    sets = [("base", None, None)] + [(f"{prm}={v:g}", prm, v) for prm, vals in SENS.items() for v in vals]
    jobs = [(s_, prm, v, sd, pl) for s_, prm, v in sets for sd in SEEDS for pl in ARMS]
    bad = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(_safe, j) for j in jobs]), 1):
            pth, st = f.result()
            bad += st.startswith("HATA")
            if st.startswith("HATA") or i % 100 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(jobs)} {os.path.basename(pth)} {st}", flush=True)
    print(f"BITTI {len(jobs)} is, {bad} hata", flush=True)


if __name__ == "__main__":
    main()
