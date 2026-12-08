# -*- coding: utf-8 -*-
"""R1 2x2 ayristirma deneyi: {sira bantlari, PSB} x {statik, yeniden planlamali}.

Editor elestirisi (COMPAG-D-26-12160): statik sira bantlariyla karsilastirma, planlayicinin
katkisini yeniden planlamanin katkisindan ayirmiyor. Kollar:
  rowblock     sira bantlari, statik (makaledeki taban)
  rowblock_r   sabit bantlar + her kasa donusunde bant ici yeniden planlama
  rowblock_rr  her kasa donusunde kalan isin yeniden bantlanmasi
  psb_static / static   PSB, yalniz baslangic plani
  psb          PSB-MT/R (her donuste yeniden plan)
Bahce/gecis/tohum/filo: harvest_grid_bench ve harvest_bench ile ayni (50 + 40 eslesmis kosum).
Hasat egrisi (curve) kaydedilir: es-hasat suresi icin.
NOT: plan_time yuklu makinede olculmustur; makalede raporlanmaz.

Kosum:  python experiments/r1_factorial.py --workers 3
Ozet:   python experiments/r1_factorial.py --ozet
Cikti:  out/r1_grid/*.json, out/r1_rows/*.json, out/r1_factorial_ozet.json
"""
from __future__ import annotations
import os
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, glob, json, math, sys, time, traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harvest_grid_bench as HG   # noqa: E402
import harvest_bench as HB        # noqa: E402

OUT = {"grid": os.path.join(HERE, "out", "r1_grid"), "rows": os.path.join(HERE, "out", "r1_rows")}
OLD = {"grid": HG.OUT, "rows": HB.OUT}
ARMS = {"grid": ("rowblock", "rowblock_r", "rowblock_rr", "psb_static", "psb"),
        "rows": ("rowblock", "rowblock_r", "rowblock_rr", "static", "psb")}
# Model ayarlari (--ayar): temel (base) disinda cikti out/r1_<tur>_<ayar>/ altina yazilir.
#  var : degisken hasat suresi (deneme CV 0.5, agac carpani sigma 0.3, drone'lara rastgele dagilim)
#  bay : kasa degisim noktasi sinirli (8 platforma 1 nokta)
#  sep : calisma alani ayrimi (izgara: D_SEP 8 m; sira: aralik kilidi)
#  full: hepsi
VAR = dict(PICK_CV=0.5, PICK_TREE_SD=0.3, DRONE_SPLIT=1)
AYAR = {"base": ({}, {}, 0), "var": (VAR, VAR, 0), "bay": ({}, {}, 8),
        "sep": (dict(D_SEP=800.0), dict(ALLEY_LOCK=1), 0),
        "sep4": (dict(D_SEP=400.0), dict(ALLEY_LOCK=1), 0),
        "full": (dict(VAR, D_SEP=800.0), dict(VAR, ALLEY_LOCK=1), 8),
        # yakinlik modeli: iki ailede AYNI kural (8 m icinde es zamanli hizmet yasak); sira bahcesinde ayni aralik icinde
        "prox": (dict(D_SEP=800.0), dict(ALLEY_SEP=800.0), 0),
        "fullp": (dict(VAR, D_SEP=800.0), dict(VAR, ALLEY_SEP=800.0), 8),
        # saha olcegi toplama verimi (4 drone x 22 s ~ 0.18 deneme/s; cok kollu hasat makinelerinin olculen verimi):
        # slow: ayni filo; slowk: filo yeni verime gore yeniden boyutlanir (ilk geciste ~6 saat)
        "slow": (dict(VAR, D_SEP=800.0, T_PICK=22.0), dict(VAR, ALLEY_SEP=800.0, T_PICK=22.0), 8),
        "slowk": (dict(VAR, D_SEP=800.0, T_PICK=22.0), dict(VAR, ALLEY_SEP=800.0, T_PICK=22.0), 8)}
RESIZE = ("slowk",)
EXTRA = {"grid": ("greedy", "kd", "kdsteal"), "rows": ("greedy",)}
CUR = ["base"]
PFX = ["r1"]          # r1 = sinama kumesi (tohum 1-5); r1dev = gelistirme kumesi (tohum 11-13)
DEV = dict(seeds=(11, 12, 13), grid=("rect1ha", "osm2ha", "osm5ha"), rows=("syn1ha", "osm2ha"))


def set_ayar(name):
    CUR[0] = name
    if name != "base" or PFX[0] != "r1":
        for kind in ("grid", "rows"):
            OUT[kind] = os.path.join(HERE, "out", f"{PFX[0]}_{kind}_{name}")
STATIC = {"grid": "psb_static", "rows": "static"}
INTS = ("picked", "unripe_picked", "trips", "partial", "plans", "k", "n_trees")


def run(job):
    kind, tag, ps, seed, pl, k, ayar = job
    set_ayar(ayar)
    path = os.path.join(OUT[kind], f"{tag}__{ps}__s{seed}__{pl}.json")
    if os.path.exists(path):
        return path, "hazir"
    t0 = time.perf_counter()
    og, orr, per = AYAR[ayar]
    if kind == "grid":
        poly, phi = HG.geometry(tag, seed)
        pk = HG.params("pass1", **(og if ayar in RESIZE else {}))
        k = HG.fleet(HG.S.build(poly, phi, seed=seed, p=pk), pk)
        p = HG.params(ps, **og, **(dict(N_BAYS=max(1, math.ceil(k / per))) if per else {}))
        o = HG.S.build(poly, phi, seed=seed, p=p)
        st = HG.S.simulate(o, k, pl, seed=seed, p=p, curve=True)
    else:
        p = HB.params(ps, **orr, **(dict(N_BAYS=max(1, math.ceil(k / per))) if per else {}))
        poly, phi = HB.geometry(tag)
        o = HB.S.build(poly, phi, None, seed=seed, p=p)
        st = HB.S.simulate(o, k, pl, seed=seed, p=p, curve=True)
    st.update(kind=kind, tag=tag, passname=ps, seed=seed, planner=pl, k=k, n_trees=o["n_trees"], ayar=ayar,
              n_bays=int(p.get("N_BAYS", 0)), wall=time.perf_counter() - t0)
    with open(path + ".tmp", "w") as f:
        json.dump(st, f)
    os.replace(path + ".tmp", path)
    return path, f"ok gorev={st['mission_s'] / 3600:.2f} h hasat={st['recall']:.4f} k={k} wall={st['wall']:.1f}s"


def _safe(job):
    try:
        return run(job)
    except Exception:
        return str(job), "HATA " + traceback.format_exc()[-1200:]


def t_iso(r, Y):
    """Birikimli olgun hasadin Y'ye ulastigi an [s]."""
    i = int(np.searchsorted(np.asarray(r["curve_r"]), Y, side="left"))
    return float(r["curve_t"][min(i, len(r["curve_t"]) - 1)])


def ozet():
    from scipy.stats import t as student_t

    def ci(v):
        v = np.asarray(v, float)
        g = len(v)
        h = float(student_t.ppf(0.975, g - 1) * np.std(v, ddof=1) / np.sqrt(g))
        return float(v.mean()), h

    res = {}
    for kind in ("grid", "rows"):
        D = defaultdict(dict)
        for f in glob.glob(os.path.join(OUT[kind], "*.json")):
            r = json.load(open(f))
            D[(r["tag"], r["passname"], r["seed"])][r["planner"]] = r
        arms, S_ = ARMS[kind], STATIC[kind]
        full = {key: v for key, v in D.items() if all(a in v for a in arms)}
        print(f"\n===== {kind}: {len(full)} eslesmis kume (bahce, gecis, tohum), {len(arms)} kol =====")
        # gerileme: psb ve rowblock eski kayitlarla ayni mi (yalniz temel ayarda)
        nbad = n = 0
        for (tag, ps, seed), v in (full.items() if CUR[0] == "base" else ()):
            for pl in ("psb", "rowblock", S_) if kind == "rows" else ("psb", "rowblock"):
                ref = json.load(open(os.path.join(OLD[kind], f"{tag}__{ps}__s{seed}__{pl}.json")))
                n += 1
                nbad += any(v[pl][f] != ref[f] for f in INTS) or abs((v[pl]["mission_s"] - v[pl]["first_plan"]) - (ref["mission_s"] - ref["first_plan"])) > 1.0
        print(f"gerileme (eski kayitla ayni): {n - nbad}/{n}")
        # kol basina ortalama
        print(f"{'kol':12s} {'gecis':7s} {'gorev[h]':>9s} {'hasat[%]':>9s} {'olgun/saat':>11s} {'sefer':>7s} {'cakisma[pl-sa]':>15s} {'kasa[pl-sa]':>12s}")
        for ps in ("pass1", "sparse"):
            for a in arms + tuple(e for e in EXTRA[kind] if all(e in v for v in full.values())):
                rr = [v[a] for (t_, p_, s_), v in full.items() if p_ == ps]
                print(f"{a:12s} {ps:7s} {np.mean([x['mission_s'] for x in rr]) / 3600:9.3f} {100 * np.mean([x['recall'] for x in rr]):9.2f} "
                      f"{np.mean([x['picked'] / x['mission_s'] * 3600 for x in rr]):11.0f} {np.mean([x['trips'] for x in rr]):7.1f} "
                      f"{np.mean([x.get('wait_conf', 0.0) for x in rr]) / 3600:15.2f} {np.mean([x.get('wait_bay', 0.0) for x in rr]) / 3600:12.2f}")
        # eslesmis karsilastirmalar (A - B; negatif dT = A daha hizli), bahce-gecis kumeli %95 GA
        comps = (("yeniden planlama | sira bandi (sabit bant)", "rowblock_r", "rowblock"),
                 ("yeniden planlama | sira bandi (yeniden bant)", "rowblock_rr", "rowblock"),
                 ("yeniden planlama | PSB", "psb", S_),
                 ("planlayici | statik", S_, "rowblock"),
                 ("planlayici | yeniden planlamali (sabit bant)", "psb", "rowblock_r"),
                 ("planlayici | yeniden planlamali (yeniden bant)", "psb", "rowblock_rr"),
                 ("makaledeki karsilastirma (karisik)", "psb", "rowblock")) + tuple(
                     (f"psb - {e}", "psb", e) for e in EXTRA[kind] if all(e in v for v in full.values()))
        res[kind] = {}
        for scope in ("tum", "pass1", "sparse"):
            print(f"\n-- {kind} / {scope}: A-B; dT [%], d hasat payi [yp], d olgun/saat [%], es-hasat dT [%], A hizli [%kosum] --")
            for label, A, B in comps:
                cl = defaultdict(list)
                wins = []
                for (tag, ps, seed), v in full.items():
                    if scope != "tum" and ps != scope:
                        continue
                    a, b = v[A], v[B]
                    Y = min(x["picked"] for x in v.values())          # kumedeki en dusuk son hasat
                    Yab = min(a["picked"], b["picked"])
                    cl[(tag, ps)].append((100 * (a["mission_s"] / b["mission_s"] - 1), 100 * (a["recall"] - b["recall"]),
                                          100 * ((a["picked"] / a["mission_s"]) / (b["picked"] / b["mission_s"]) - 1),
                                          100 * (t_iso(a, Yab) / t_iso(b, Yab) - 1),
                                          100 * (t_iso(a, 0.95 * Y) / t_iso(b, 0.95 * Y) - 1)))
                    wins.append(a["mission_s"] < b["mission_s"])
                V = np.array([np.mean(x, axis=0) for _, x in sorted(cl.items())])
                cells = [ci(V[:, j]) for j in range(V.shape[1])]
                res[kind][f"{scope}|{A}|{B}"] = dict(label=label, groups=len(V), runs=len(wins), win=100 * float(np.mean(wins)),
                                                     dT=cells[0], dRipe=cells[1], dThr=cells[2], dTiso=cells[3], dTiso95=cells[4])
                print(f"{label:48s} {A:>11s} - {B:11s} " + "  ".join(f"{m:+6.1f} [{m - h:+6.1f},{m + h:+6.1f}]" for m, h in cells[:4])
                      + f"  {100 * np.mean(wins):5.0f}  (g={len(V)}, n={len(wins)})")
    with open(os.path.join(HERE, "out", "r1_factorial_ozet.json" if CUR[0] == "base" else f"r1_factorial_ozet_{CUR[0]}.json"), "w") as f:
        json.dump(res, f, indent=1)


FROZEN = ("mtsp/mt.py", "mtsp/mtr.py", "mtsp/gridplan.py", "sim/grid_sim.py", "sim/platform_sim.py")
FREEZE = os.path.join(HERE, "out", "r1_dondurma.json")
if not os.path.exists(FREEZE):                    # public repository: frozen checksums are tracked here
    FREEZE = os.path.join(HERE, "results_r1", "r1_dondurma.json")


def code_sha():
    import hashlib
    root = os.path.dirname(HERE)
    return {f: hashlib.sha1(open(os.path.join(root, f), "rb").read()).hexdigest() for f in FROZEN}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ozet", action="store_true")
    ap.add_argument("--ayar", default="base", choices=sorted(AYAR))
    ap.add_argument("--ek", action="store_true", help="ek kollar: greedy, kd, kdsteal")
    ap.add_argument("--kume", default="test", choices=("test", "dev"))
    ap.add_argument("--tur", default="", choices=("", "grid", "rows"), help="yalniz bu bahce ailesi")
    ap.add_argument("--kollar", default="", help="virgullu ek kol adlari (yalniz gelistirme kumesinde yeni varyantlar)")
    ap.add_argument("--dondur", action="store_true", help="kod ozetini (sha1) dondurma dosyasina yaz ve cik")
    ap.add_argument("--dondurulmus", action="store_true",
                    help="sinama kumesinde --kollar: yalniz kod ozeti dondurma dosyasiyla ayniysa")
    a = ap.parse_args()
    if a.dondur:
        with open(FREEZE, "w") as f:
            json.dump(dict(zaman=time.strftime("%Y-%m-%d %H:%M:%S"), yontem="psb_b", sha1=code_sha()), f, indent=1)
        print(open(FREEZE).read())
        return
    if a.kume == "dev":
        PFX[0] = "r1dev"
    elif a.kollar:
        if not a.dondurulmus:
            sys.exit("yeni varyantlar yalniz gelistirme kumesinde kosulur (--kume dev); sinama icin --dondurulmus")
        if not os.path.exists(FREEZE) or json.load(open(FREEZE))["sha1"] != code_sha():
            sys.exit("DONDURMA UYUSMUYOR: kod ozeti dondurma dosyasindan farkli; sinama kosulmadi")
    set_ayar(a.ayar)
    if a.ozet:
        return ozet()
    for d in OUT.values():
        os.makedirs(d, exist_ok=True)
    new = tuple(x for x in a.kollar.split(",") if x)
    ag = ARMS["grid"] + (EXTRA["grid"] if a.ek else ()) + new
    ar = ARMS["rows"] + (EXTRA["rows"] if a.ek else ()) + new
    dev = a.kume == "dev"
    seeds = DEV["seeds"] if dev else HG.SEEDS
    jobs = [] if a.tur == "rows" else [("grid", tag, ps, sd, pl, None, a.ayar) for tag, _ in HG.ORCH if not dev or tag in DEV["grid"]
                                       for ps in HG.PASSES for sd in seeds for pl in ag]
    for tag, _ in HB.ORCH:
        if a.tur == "grid" or (dev and tag not in DEV["rows"]):
            continue
        k = HB.fleet(tag, HB.params("pass1", **AYAR[a.ayar][1]) if a.ayar in RESIZE else None)
        jobs += [("rows", tag, ps, sd, pl, k, a.ayar) for ps in HB.PASSES for sd in seeds for pl in ar]
    bad = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_safe, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            pth, st = f.result()
            bad += st.startswith("HATA")
            print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(jobs)} {os.path.basename(pth)} {st}", flush=True)
    print(f"BITTI {len(jobs)} is, {bad} hata", flush=True)


if __name__ == "__main__":
    main()
