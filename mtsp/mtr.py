# -*- coding: utf-8 -*-
"""Sira araligi kisitli, kasa kapasiteli cok seferli min-max planlama (PSB-MT/R).

Hedefler sira araliklarindaki duraklardir: dugum i = (aralik a_i, aralik
boyunca konum s_i). Platform yalniz sira araliklari boyunca ve bas tarlada
(araligin iki ucu arasinda) ilerler:
  d(i, j) = |s_i - s_j|                                  ayni aralikta
          = min_{u, w in uclar} |s_i - u| + |e_u - e_w| + |w - s_j| + c_turn   farkli aralikta
(|e_u - e_w|: iki uc noktasi arasi Oklid -- bas tarla yolu). Depo bas tarladaki
istasyondur: d(D, i) = min_u |D - e_u| + |u - s_i|.
Sefer (kasa turu): istasyondan cikar, duraklara ugrar, kasa dolunca (toplam
talep <= Q) istasyona doner; istasyonda kasa degisimi t_bin. Amac: son
platformun bitis zamani.

PSB-MT/R: (1) dev tur = sira araliklarinin yilan (serpantin) sirasi ve
varyantlari; (2) kapasiteye uygun seferlere toplam sureyi en kucukleyen optimal
bolme (dinamik programlama); (3) seferlerin platformlara atanmasi (mt.assign:
musaitlik zamanli LPT + tasima/degistirme).
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit

from . import mt


@njit(cache=True, inline="always")
def _dist(i, j, A, S, E0, E1, turn, EE):
    """Ayni aralikta |s_i - s_j|; farkli aralikta uca git, bas tarla yolu
    (EE: uc-uc en kisa yol), ucdan hedefe; + donus cezasi."""
    a, b = A[i], A[j]
    if a == b:
        return abs(S[i] - S[j])
    best = 1e300
    for u in range(2):
        su = E0[a, 2] if u == 0 else E1[a, 2]
        for w in range(2):
            sw = E0[b, 2] if w == 0 else E1[b, 2]
            d = abs(S[i] - su) + EE[2 * a + u, 2 * b + w] + abs(sw - S[j])
            if d < best:
                best = d
    return best + turn


@njit(cache=True, inline="always")
def _dist_depot(i, A, S, E0, E1, SE):
    a = A[i]
    d0 = SE[2 * a] + abs(S[i] - E0[a, 2])
    d1 = SE[2 * a + 1] + abs(S[i] - E1[a, 2])
    return min(d0, d1)


@njit(cache=True, nogil=True)
def route_time(r, A, S, E0, E1, turn, EE, SE, v, svc):
    if len(r) == 0:
        return 0.0
    d = _dist_depot(r[0], A, S, E0, E1, SE) + _dist_depot(r[-1], A, S, E0, E1, SE)
    for q in range(len(r) - 1):
        d += _dist(r[q], r[q + 1], A, S, E0, E1, turn, EE)
    t = d / v
    for q in range(len(r)):
        t += svc[r[q]]
    return t


@njit(cache=True, nogil=True)
def _split_cap(g, A, S, E0, E1, turn, EE, SE, v, svc, dem, Q, t_bin):
    n = len(g)
    f = np.full(n + 1, np.inf)
    prv = np.full(n + 1, -1, np.int64)
    f[0] = 0.0
    for i in range(n):
        if not np.isfinite(f[i]):
            continue
        path = 0.0
        load = 0.0
        sv = 0.0
        first = _dist_depot(g[i], A, S, E0, E1, SE)
        for j in range(i, n):
            if j > i:
                path += _dist(g[j - 1], g[j], A, S, E0, E1, turn, EE)
            load += dem[g[j]]
            if load > Q and j > i:
                break
            sv += svc[g[j]]
            dur = (first + path + _dist_depot(g[j], A, S, E0, E1, SE)) / v + sv
            tot = f[i] + dur + t_bin
            if tot < f[j + 1]:
                f[j + 1] = tot
                prv[j + 1] = i
            if load > Q:
                break
    cuts = []
    j = n
    while j > 0:
        cuts.append(j)
        j = prv[j]
    cuts.append(0)
    return f[n], np.array(cuts[::-1], np.int64)


def headland(E0, E1, dx, dy):
    """Bas tarla yol agi: tum aralik uclari ve istasyonun dis bukey zarfinin
    cevresi. Bir noktadan digerine: zarfa dik izdusum + cevre boyunca kisa yon
    + izdusumden noktaya. Doner: EE (2A x 2A, uc-uc), SE (2A, istasyon-uc)."""
    P = np.vstack([E0[:, :2], E1[:, :2], [[dx, dy]]])
    nA = len(E0)
    pts = sorted(map(tuple, P))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    H = np.array(lo[:-1] + up[:-1])
    seg = np.roll(H, -1, axis=0) - H
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(L)])
    per = cum[-1]

    def proj(x):
        best = None
        for q in range(len(H)):
            ab = seg[q]
            t = 0.0 if L[q] == 0 else float(np.clip(((x - H[q]) @ ab) / (L[q] ** 2), 0, 1))
            pt = H[q] + t * ab
            d = float(np.hypot(*(x - pt)))
            if best is None or d < best[0]:
                best = (d, cum[q] + t * L[q])
        return best
    ends = [E0[a, :2] if u == 0 else E1[a, :2] for a in range(nA) for u in range(2)]
    pr = [proj(np.asarray(e, float)) for e in ends]
    st = proj(np.array([dx, dy], float))
    m = len(ends)
    EE = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            arc = abs(pr[i][1] - pr[j][1])
            d = pr[i][0] + min(arc, per - arc) + pr[j][0]
            EE[i, j] = EE[j, i] = min(d, d)
    SE = np.array([st[0] + min(abs(st[1] - q[1]), per - abs(st[1] - q[1])) + q[0] for q in pr])
    return EE, SE


def headland_path(E0, E1, dx, dy, a, b):
    """Gorsellestirme icin: a ve b noktalari arasi bas tarla yolu ara noktalari
    (dis bukey zarfa izdusum, zarf koseleri boyunca kisa yon)."""
    P = np.vstack([E0[:, :2], E1[:, :2], [[dx, dy]]])
    from scipy.spatial import ConvexHull
    H = P[ConvexHull(P).vertices]
    seg = np.roll(H, -1, axis=0) - H
    L = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(L)])
    per = cum[-1]

    def proj(x):
        best = None
        for q in range(len(H)):
            t = 0.0 if L[q] == 0 else float(np.clip(((x - H[q]) @ seg[q]) / (L[q] ** 2), 0, 1))
            pt = H[q] + t * seg[q]
            d = float(np.hypot(*(x - pt)))
            if best is None or d < best[0]:
                best = (d, cum[q] + t * L[q], pt)
        return best
    pa, pb = proj(np.asarray(a, float)), proj(np.asarray(b, float))
    fwd = (pb[1] - pa[1]) % per
    step = 1 if fwd <= per - fwd else -1
    pts = [pa[2]]
    sa, sb = pa[1], pb[1]
    verts = [(cum[q], H[q]) for q in range(len(H))]
    if step == 1:
        arc = [(c_ - sa) % per for c_, _ in verts]
        inside = sorted([(x, v) for x, (c_, v) in zip(arc, verts) if 0 < x < fwd], key=lambda t: t[0])
    else:
        arc = [(sa - c_) % per for c_, _ in verts]
        inside = sorted([(x, v) for x, (c_, v) in zip(arc, verts) if 0 < x < per - fwd], key=lambda t: t[0])
    pts += [v for _, v in inside]
    pts.append(pb[2])
    return [np.asarray(q, float) for q in pts] + [np.asarray(b, float)]


class Field:
    """Sira araligi yapisi: A (dugum araligi), S (aralik boyunca konum),
    E0/E1 (aralik uclari: x, y, s), depo, donus cezasi (mesafe birimi),
    bas tarla uc-uc (EE) ve istasyon-uc (SE) yol uzunluklari."""

    def __init__(self, A, S, E0, E1, dx, dy, turn, EE=None, SE=None):
        self.A = np.ascontiguousarray(A, np.int64)
        self.S = np.ascontiguousarray(S, float)
        self.E0 = np.ascontiguousarray(E0, float)
        self.E1 = np.ascontiguousarray(E1, float)
        self.dx, self.dy, self.turn = float(dx), float(dy), float(turn)
        if EE is None:
            EE, SE = headland(self.E0, self.E1, self.dx, self.dy)
        self.EE = np.ascontiguousarray(EE, float)
        self.SE = np.ascontiguousarray(SE, float)

    def sub(self, idx):
        return Field(self.A[idx], self.S[idx], self.E0, self.E1, self.dx, self.dy, self.turn, self.EE, self.SE)

    def rtime(self, r, v, svc):
        return route_time(np.asarray(r, np.int64), self.A, self.S, self.E0, self.E1, self.turn, self.EE, self.SE,
                          v, svc)

    def matrix(self, v):
        """Tam sure matrisi (OR-Tools icin), 0 = depo."""
        n = len(self.A)
        M = np.zeros((n + 1, n + 1))
        for i in range(n):
            M[0, i + 1] = M[i + 1, 0] = _dist_depot(i, self.A, self.S, self.E0, self.E1, self.SE) / v
        M[1:, 1:] = _full(self.A, self.S, self.E0, self.E1, self.turn, self.EE) / v
        return M


@njit(cache=True, nogil=True)
def _full(A, S, E0, E1, turn, EE):
    n = len(A)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = _dist(i, j, A, S, E0, E1, turn, EE)
    return M


def serpentine(F, order=None, start_dir=0):
    """Araliklari `order` sirasinda dolasan yilan dev tur."""
    alleys = np.unique(F.A) if order is None else order
    out = []
    for q, a in enumerate(alleys):
        ids = np.where(F.A == a)[0]
        ids = ids[np.argsort(F.S[ids])]
        if (q + start_dir) % 2:
            ids = ids[::-1]
        out.append(ids)
    return np.concatenate(out).astype(np.int64) if out else np.zeros(0, np.int64)


def split(F, g, v, svc, dem, Q, t_bin):
    tot, cuts = _split_cap(g, F.A, F.S, F.E0, F.E1, F.turn, F.EE, F.SE, float(v), svc, dem, float(Q), float(t_bin))
    return tot, [g[cuts[q]:cuts[q + 1]] for q in range(len(cuts) - 1)]


def schedule(F, trips, v, svc, k, avail, t_bin, contig=False):
    trips = [np.asarray(t, np.int64) for t in trips if len(t)]
    durs = [F.rtime(t, v, svc) for t in trips]
    if contig:                      # bitisik blok atamasi; platform kendi blogunu tur sirasinda yurutur
        own, mk = mt.assign_contig(durs, k, avail, t_bin)
        return [[trips[q] for q in own[j]] for j in range(k)], mk
    own, mk = mt.assign(durs, k, avail, t_bin)
    return [[trips[q] for q in sorted(own[j], key=lambda q: F.rtime(trips[q][:1], v, svc))] for j in range(k)], mk


def solve_blocks(F, svc, dem, v, Q, k, avail=None, t_bin=120.0, cand=None, pin=None, snap=0.0, refine=2):
    """Blok-once PSB (sira bahceleri): dev tur dugum duzeyinde, musaitlige duyarli min-max ile k BITISIK
    platform bloguna bolunur, her blok kendi icinde kasa seferlerine ayrilir, agirliklar gercek blok
    sureleriyle olceklenip bolme yinelenir. pin: dugum -> platform kilidi. snap > 0: aralik icine dusen
    blok siniri, tasinan is ortalama blok isinin snap katindan azsa en yakin aralik sinirina oturtulur.
    Doner: (platform basina sefer listesi, makespan, bilgi)."""
    t0 = time.perf_counter()
    svc = np.ascontiguousarray(svc, float)
    dem = np.ascontiguousarray(dem, float)
    avail = np.zeros(k) if avail is None else np.asarray(avail, float)
    n = len(F.A)
    if n == 0:
        return [[] for _ in range(k)], float(np.max(avail)), dict(t=0.0, cand=cand)
    alleys = np.unique(F.A)
    near = int(np.argmin([min(F.SE[2 * a], F.SE[2 * a + 1]) for a in alleys]))
    cands = [alleys, alleys[::-1], np.roll(alleys, -near), np.roll(alleys[::-1], -(len(alleys) - 1 - near))]
    dep = np.minimum(F.SE[2 * F.A] + np.abs(F.S - F.E0[F.A, 2]), F.SE[2 * F.A + 1] + np.abs(F.S - F.E1[F.A, 2])) / v
    best, bcand = None, None
    for ci, order in enumerate(cands):
        for sd in (0, 1):
            if cand is not None and (ci, sd) != tuple(cand):
                continue
            g = serpentine(F, order, sd)
            Ag, Sg = F.A[g], F.S[g]
            step = np.zeros(n)
            if n > 1:
                step[:-1] = np.where(Ag[1:] == Ag[:-1], np.abs(np.diff(Sg)), F.turn) / v
            w = svc[g] + step + (2.0 * dep[g] + t_bin) * dem[g] / Q
            pg = None if pin is None else np.asarray(pin)[g]
            c0 = None
            for _ in range(refine + 1):
                cuts, _t = mt.split_minmax(w, k, avail, pg)
                if snap > 0:
                    lim = snap * w.sum() / k
                    for j in range(1, k):
                        c = cuts[j]
                        if 0 < c < n and Ag[c - 1] == Ag[c]:
                            a0 = c
                            while a0 > cuts[j - 1] and Ag[a0 - 1] == Ag[c]:
                                a0 -= 1
                            a1 = c
                            while a1 < cuts[j + 1] and Ag[a1] == Ag[c]:
                                a1 += 1
                            back, fwd = w[a0:c].sum(), w[c:a1].sum()
                            opts = []
                            if (a0 == 0 or Ag[a0 - 1] != Ag[c]) and back <= lim:      # a0 gercek aralik siniri
                                opts.append((back, a0))
                            if (a1 == n or Ag[a1] != Ag[c]) and fwd <= lim:
                                opts.append((fwd, a1))
                            if opts:
                                cuts[j] = min(opts)[1]
                plan, durs = [], np.zeros(k)
                for j in range(k):
                    seg = g[cuts[j]:cuts[j + 1]]
                    trips = split(F, seg, v, svc, dem, Q, t_bin)[1] if len(seg) else []
                    durs[j] = sum(F.rtime(t, v, svc) for t in trips) + t_bin * max(len(trips) - 1, 0)
                    plan.append(trips)
                mk = max([avail[j] + durs[j] for j in range(k) if plan[j]] or [float(np.max(avail))])
                if c0 is None or mk < c0[0] - 1e-9:
                    c0 = (mk, plan)
                for j in range(k):
                    sw = w[cuts[j]:cuts[j + 1]].sum()
                    if sw > 0 and durs[j] > 0:
                        w[cuts[j]:cuts[j + 1]] *= durs[j] / sw
            if best is None or c0[0] < best[0] - 1e-9:
                best, bcand = c0, (ci, sd)
    return best[1], best[0], dict(t=time.perf_counter() - t0, cand=bcand)


def solve_excl(F, idx, svc, dem, v, Q, k, avail, t_bin, j, rel, theta=300.0, refine=2):
    """Dislama duyarli blok-once PSB (sira bahceleri): kalkan j platformunun seferleri.
    Sira araligi isi seridir (aralik kilidi); dengeleme, dislama kisitli cizelgeleme olarak kurulur:
    araliklar once UYGUN olanlar (tahmini bosalma zamani rel[a] <= varis + theta), kalan isi en cok olan
    once (LRPT; is bir kasa seferinin isi cinsinden yuvarlanir, esitlikte aralik sirasi) dizilir, uygun
    olmayanlar bosalma zamanina gore arkaya eklenir. j siranin basina, oteki platformlar musaitlik sirasina
    konur; blok buyuklugu musaitlige duyarli min-max bolmeyle belirlenir (gorev sonu dengesi) ve j'nin blogu
    uygun araliklarla sinirlanir. Uygun aralik yoksa bos liste doner (platform depoda bekler).
    F: TUM duraklarin alani; idx: havuz (global); svc, dem: global diziler; rel: {aralik: sure}.
    Doner: j'nin sefer listesi (global indeks)."""
    idx = np.asarray(idx, np.int64)
    n = len(idx)
    if n == 0:
        return []
    sub = F.sub(idx)
    A, S = sub.A, sub.S
    svc_l = np.ascontiguousarray(np.asarray(svc, float)[idx])
    dem_l = np.ascontiguousarray(np.asarray(dem, float)[idx])
    avail = np.asarray(avail, float)
    dep = np.minimum(sub.SE[2 * A] + np.abs(S - sub.E0[A, 2]), sub.SE[2 * A + 1] + np.abs(S - sub.E1[A, 2])) / v
    base = svc_l + (2.0 * dep + t_bin) * dem_l / Q
    unit = max(base.sum() / max(dem_l.sum() / Q, 1.0), 1e-9)          # bir kasa seferinin isi
    el, ne = [], []
    for a in np.unique(A):
        ids = np.where(A == a)[0]
        ids = ids[np.argsort(S[ids])]
        W = base[ids].sum() + (S[ids[-1]] - S[ids[0]]) / v
        r = float(rel.get(int(a), 0.0))
        if r <= dep[ids].min() + theta:
            el.append((-int(round(W / unit)), int(a), ids))
        else:
            ne.append((r, int(a), ids))
    if not el:
        return []
    el.sort(key=lambda x: x[:2])
    ne.sort(key=lambda x: x[:2])
    g, cur = [], -1
    for _key, _a, ids in el + ne:
        if cur < 0:
            fwd = dep[ids[0]] <= dep[ids[-1]]
        else:
            fwd = _dist(cur, ids[0], A, S, sub.E0, sub.E1, sub.turn, sub.EE) <= \
                _dist(cur, ids[-1], A, S, sub.E0, sub.E1, sub.turn, sub.EE)
        ids = ids if fwd else ids[::-1]
        g.append(ids)
        cur = int(ids[-1])
    n_el = sum(len(x[2]) for x in el)
    g = np.concatenate(g).astype(np.int64)
    Ag, Sg = A[g], S[g]
    step = np.zeros(n)
    if n > 1:
        step[:-1] = np.abs(np.diff(Sg)) / v
        for q in np.where(Ag[1:] != Ag[:-1])[0]:
            step[q] = _dist(g[q], g[q + 1], A, S, sub.E0, sub.E1, sub.turn, sub.EE) / v
    w = base[g] + step
    oth = sorted((i for i in range(k) if i != j), key=lambda i: (avail[i], i))
    av = avail[np.array([j] + oth)]
    pin = np.full(n, -1, np.int64)
    best = None
    for _ in range(refine + 1):
        cuts, _t = mt.split_minmax_nb(w, av, pin)
        durs = np.zeros(k)
        for q in range(k):
            seg = g[cuts[q]:cuts[q + 1]]
            if len(seg):
                trips = split(sub, seg, v, svc_l, dem_l, Q, t_bin)[1]
                durs[q] = sum(sub.rtime(t, v, svc_l) for t in trips) + t_bin * max(len(trips) - 1, 0)
        mk = float(np.max(av + durs))
        if best is None or mk < best[0] - 1e-9:
            best = (mk, int(cuts[1]))
        for q in range(k):
            sw = w[cuts[q]:cuts[q + 1]].sum()
            if sw > 0 and durs[q] > 0:
                w[cuts[q]:cuts[q + 1]] *= durs[q] / sw
    seg = g[:min(best[1], n_el)]
    if not len(seg):
        return []
    return [idx[np.asarray(t, np.int64)] for t in split(sub, seg, v, svc_l, dem_l, Q, t_bin)[1]]


def solve_owner(F, idx, svc, dem, v, Q, k, avail, t_bin, anchors, flying=(), cand=None, alley_pin=False, refine=2,
                eps=0.02):
    """Capa sirali blok-once PSB (sira bahceleri). F: TUM duraklarin alani; idx: havuz (global); svc, dem:
    global diziler; anchors: {platform: durak} = ucustaki platformlarin surmekte olan seferinin son duragi.
    alley_pin: capanin araligindaki havuz duraklari sahibine kilitli.
    Doner: (platform basina sefer listesi [global indeks], makespan, bilgi)."""
    t0 = time.perf_counter()
    idx = np.asarray(idx, np.int64)
    avail = np.asarray(avail, float)
    marks = np.array(sorted(set(int(a) for a in anchors.values())), np.int64)
    extra = np.setdiff1d(marks, idx)
    allidx = np.concatenate([idx, extra]) if len(extra) else idx
    n = len(allidx)
    if len(idx) == 0:
        return [[] for _ in range(k)], float(np.max(avail)), dict(t=0.0, cand=cand)
    loc = {int(a): q for q, a in enumerate(allidx)}
    real_l = np.zeros(n, bool)
    real_l[:len(idx)] = True
    sub = F.sub(allidx)
    svc_l = np.where(real_l, np.asarray(svc, float)[allidx], 0.0)
    dem_l = np.where(real_l, np.asarray(dem, float)[allidx], 0.0)
    alleys = np.unique(sub.A)
    near = int(np.argmin([min(sub.SE[2 * a], sub.SE[2 * a + 1]) for a in alleys]))
    cands = [alleys, alleys[::-1], np.roll(alleys, -near), np.roll(alleys[::-1], -(len(alleys) - 1 - near))]
    dep = np.minimum(sub.SE[2 * sub.A] + np.abs(sub.S - sub.E0[sub.A, 2]),
                     sub.SE[2 * sub.A + 1] + np.abs(sub.S - sub.E1[sub.A, 2])) / v
    best, bcand = None, None
    for ci, order_a in enumerate(cands):
        for sd in (0, 1):
            if cand is not None and (ci, sd) != tuple(cand):
                continue
            g = serpentine(sub, order_a, sd)
            pos = np.empty(n, np.int64)
            pos[g] = np.arange(n)
            Ag, Sg, real = sub.A[g], sub.S[g], real_l[g]
            step = np.zeros(n)
            if n > 1:
                step[:-1] = np.where(Ag[1:] == Ag[:-1], np.abs(np.diff(Sg)), sub.turn) / v
            w = np.where(real, svc_l[g] + step + (2.0 * dep[g] + t_bin) * dem_l[g] / Q, 0.0)
            mark_pos = {i: int(pos[loc[int(a)]]) for i, a in anchors.items()}
            zone_idx = {i: np.where(Ag == F.A[int(a)])[0] for i, a in anchors.items() if i in flying} if alley_pin else {}
            order, pin = mt.owner_order(w, k, avail, mark_pos, zone_idx, n,
                                        movable=[i for i in anchors if i not in flying], eps=eps)
            av = avail[np.array(order)]
            c0 = None
            for _ in range(refine + 1):
                cuts, _t = mt.split_minmax_nb(w, av, pin)
                plan, durs = [None] * k, np.zeros(k)
                for p, i in enumerate(order):
                    seg = g[cuts[p]:cuts[p + 1]]
                    seg = seg[real_l[seg]]
                    trips = split(sub, seg, v, svc_l, dem_l, Q, t_bin)[1] if len(seg) else []
                    durs[p] = sum(sub.rtime(t, v, svc_l) for t in trips) + t_bin * max(len(trips) - 1, 0)
                    plan[i] = [allidx[np.asarray(t, np.int64)] for t in trips]
                mk = max([av[p] + durs[p] for p in range(k) if plan[order[p]]] or [float(np.max(avail))])
                if c0 is None or mk < c0[0] - 1e-9:
                    c0 = (mk, plan)
                for p in range(k):
                    sw = w[cuts[p]:cuts[p + 1]].sum()
                    if sw > 0 and durs[p] > 0:
                        w[cuts[p]:cuts[p + 1]] *= durs[p] / sw
            if best is None or c0[0] < best[0] - 1e-9:
                best, bcand = c0, (ci, sd)
    return best[1], best[0], dict(t=time.perf_counter() - t0, cand=bcand)


def solve(F, svc, dem, v, Q, k, avail=None, t_bin=120.0, budget=0.0, seed=1, contig=False, cand=None):
    """Doner: (platform basina sefer listesi, makespan, bilgi).
    cand=(aday no, yon): dev tur adayi sabitlenir (yeniden planlamalar arasinda tur yonu degismez);
    bilgi['cand'] secilen adayi verir."""
    t0 = time.perf_counter()
    svc = np.ascontiguousarray(svc, float)
    dem = np.ascontiguousarray(dem, float)
    avail = np.zeros(k) if avail is None else np.asarray(avail, float)
    n = len(F.A)
    if n == 0:
        return [[] for _ in range(k)], float(np.max(avail)), dict(t=0.0)
    alleys = np.unique(F.A)
    # depoya yakin araliktan baslayan iki yon, iki baslangic yonu
    near = int(np.argmin([min(F.SE[2 * a], F.SE[2 * a + 1]) for a in alleys]))
    cands = [alleys, alleys[::-1], np.roll(alleys, -near), np.roll(alleys[::-1], -(len(alleys) - 1 - near))]
    best = None
    bcand = None
    rng = np.random.default_rng(seed)
    it = 0
    while True:
        for ci, order in enumerate(cands):
            for sd in (0, 1):
                if cand is not None and it == 0 and (ci, sd) != tuple(cand):
                    continue
                g = serpentine(F, order, sd)
                _, trips = split(F, g, v, svc, dem, Q, t_bin)
                sc, mk = schedule(F, trips, v, svc, k, avail, t_bin, contig)
                if best is None or mk < best[0] - 1e-9:
                    best = (mk, sc)
                    bcand = (ci, sd) if it == 0 else bcand
        it += 1
        if budget <= 0 or time.perf_counter() - t0 > budget:
            break
        # LNS: aralik sirasinda rastgele blok ters cevirme
        base = cands[int(rng.integers(len(cands)))].copy()
        if len(base) < 2:
            break
        a, b = np.sort(rng.choice(len(base), 2, replace=False))
        base[a:b + 1] = base[a:b + 1][::-1]
        cands = [base]
    return best[1], best[0], dict(t=time.perf_counter() - t0, iters=it, cand=bcand)
