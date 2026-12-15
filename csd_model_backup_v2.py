"""
csd_model_backup_v2.py - model core for csd_gui_backup_v2.py (no GUI code, so it can also be run from
scripts and in worker processes).

Version 2 = the original first-draft model (csd_model_backup.py) with the same equations,
K+ handling and defaults, plus the sourced data only:
  - Cell types: Pospischil 2008 per-type gNa, gKd, gM, tau_max, VT (RS Fig 2a, FS Fig 4,
    LTS Fig 9, RS-inhibitory Fig 2b) and per-type leak (gleak, Eleak); IT for the LTS (SST)
    cell (gT 0.4, Vx -7, ECa 120 mV fixed, Ca2+ not tracked). LTS tau_max: Fig 9 gives none,
    default 4 s [G].
    The leak is mapped onto the original leak structure: per type, gleak is split in the
    original proportions K : Na : fixed = 0.03 : 0.005 : 0.05, and the fixed part's reversal
    is set so that the total leak reverses at Eleak at the initial concentrations.
  - Layer composition: layerFrac (Choi 2006, L1 assumed), layerN (Alonso-Nanclares 2008
    densities), typeFrac (Fang 2022 MERFISH totals, per-layer split approximate).
  - SCN5A share of gNa: Human Protein Atlas single-nucleus class means (E 0.15%, MGE 0.32%,
    CGE 0.94%), flat across layers.
  Connectivity tables (conn_tables) are unchanged from the original.

  run_model(P, label, progress)   one simulation; P from default_params()
  run_job(i, label, P)            same, for a process pool (progress/cancel via pool_init)

The time loop (_kernel) is compiled with numba; the first call in a fresh install
compiles it (~10-20 s) and caches the result in __pycache__.
"""
import math
import numpy as np
from numba import njit

RTF = 26.7          # mV at 37 C
F = 96485.0         # C/mol
TYPES = ['E', 'PV', 'SST', 'VIP']
LAYERS = ['L1/2', 'L3', 'L4', 'L5', 'L6']


# =============================================================================
#  MODEL
# =============================================================================
class Cancelled(Exception):
    pass


def vtrap(x, y):
    z = x / y
    small = np.abs(z) < 1e-6
    return np.where(small, y, x / np.expm1(np.where(small, 1.0, z)))


def default_params():
    """Source key: [S] Campagnola 2022 supplement, [A] your artifact notes,
    [P] Pospischil 2008 (approximate), [G] educated guess."""
    return dict(
        seed=1, L=2.0, thick=2.71,                                   # mm; thickness Demirci & Holland 2022 [A]
        layerFrac=np.array([0.166, 0.414, 0.067, 0.174, 0.178]),     # Choi 2006, L1 assumed 9% [L]
        layerN=np.array([22, 31, 15, 19, 13]),                       # Alonso-Nanclares 2008 densities [L]
        typeFrac=np.array([[0.60, 0.048, 0.072, 0.280],              # rows layers; cols E PV SST VIP(+LAMP5)
                           [0.70, 0.075, 0.084, 0.141],              # Fang 2022 totals; per-layer split
                           [0.75, 0.095, 0.095, 0.060],              # approximate [L][G]
                           [0.72, 0.092, 0.118, 0.070],
                           [0.78, 0.066, 0.092, 0.062]]),
        dt=0.1, dtK=1.0, tSettle=0.3, T=45.0, recDt=10.0, snapDt=500.0, spkThr=-10.0,
        # Pospischil 2008 per type (E RS Fig 2a, PV FS Fig 4, SST LTS Fig 9, VIP RS-inh Fig 2b) [P]
        gNa=np.array([56.0, 58.0, 50.0, 10.0]), gK=np.array([6.0, 3.9, 4.0, 2.1]),
        gM=np.array([0.075, 0.0787, 0.028, 0.098]), VT=np.array([-56.2, -57.9, -50.0, -67.9]),
        tauMax=np.array([608.0, 502.0, 4000.0, 934.0]),              # LTS: none in Fig 9 -> 4 s [G]
        gleak=np.array([0.0205, 0.038, 0.019, 0.0133]), Eleak=np.array([-70.3, -70.4, -50.0, -56.2]),
        gT=np.array([0.0, 0.0, 0.4, 0.0]), Vx=np.array([2.0, 2.0, -7.0, 2.0]), ECa=120.0,
        gNaP=np.array([0.03, 0.01, 0.02, 0.03]),                     # gNaP [G]
        layerNaPW=np.array([1, 1, 1, 1.5, 1.5]), napV12=52., napK=5., Cm=1.0,
        gKl=0.03, gNal=0.005, gCl=0.05, ECl=-68., Eampa=0., Egaba=-75., Vinit=-72.,         # leak PROPORTIONS (see header) [G]
        Nao=145., Nai0=20., Ki0=130., pumpRho=2.5, SVi=3000., alpha=0.09, homTau=120.,     # [G, tuned]
        scn5aFrac=np.array([0.0015, 0.0032, 0.0032, 0.0094]),        # SCN5A share of gNa, HPA class means [H]
        scn5aLayerW=np.array([1.0, 1.0, 1.0, 1.0, 1.0]), scn5aScale=1.0,   # no layer data: flat
        nav15_dVact=0., nav15_dVinact=0.,
        mut=dict(peakScale=1., dVact=0., dVinact=0., tauInactScale=1., lateFrac=0., recScale=1.),
        mutFrac=0.0,
        synTauE=2., synTauI=6., bgRate=400., bgW=0.004,
        wEE=0.0039, wEI=0.0095, wIE=0.0067, wII=0.0060,              # mS/cm2 from human 90th-pct PSPs [S]
        Udep=np.array([0.08, 0.2]), tauRec=500.0,                    # short-term depression per spike, E / I presyn [S]
        k=dict(NG=64, sigma=0.2, D=7.7e-7, K0=3.5, k1=8e-6, k2=8e-4, Bmax=40., Vup=0.002, Kmup=10.,
               tauBath=2e4, bolus=50., trigX=0.2, trigY=0.2, trigR=0.25, thr=15.),         # tuned [G]
        targetInDeg=10.0, connScale=4.0, sigmaC=0.13, sigmaS=0.26, wS=0.2,
        # External (thalamic-like) Poisson drive. Pospischil 2008 drives single-compartment
        # cylinders (L = d) with current in nA; here each target cell gets an independent
        # Poisson train of AMPA-like conductance events (nS) plus an optional DC current (nA),
        # both converted to per-area units with that cell's membrane area pi*d*L = pi*d^2.
        cellD=np.array([61.4, 56.9, 89.2, 61.8]),                    # um, L = d: RS Fig2a, FS Fig4, LTS Fig9, RS-inh Fig2b [P]
        inp=dict(rate=1000., w=1.0, tau=2.0, dc=0.0, start=0.0, stop=200.),  # Hz per cell, nS, ms, nA, s, s [G]
        inLayerW=np.array([0., 0., 1., 0., 0.]),                     # input weight per layer: L4 only
        inTypeW=np.array([1., 0., 0., 0.]),                          # input weight per type: E only
    )


def conn_tables():
    """pmax pre x post (E PV SST VIP) and layer factor post x pre (L1/2 L3 L4 L5 L6)."""
    mouse = np.array([[0.11, 0.79, 0.76, 0.38],      # mouse L2/3 block, Fig S1A (pre x post)
                      [0.65, 0.79, 0.28, 0.00],
                      [0.42, 0.44, 0.17, 0.92],
                      [0.11, 0.04, 0.49, 0.05]])
    base = np.zeros((4, 4))
    base[0, 0] = 0.10                                          # human pooled, Fig S5A
    ei = mouse[0, 1:];   base[0, 1:] = ei / ei.mean() * 0.25
    ie = mouse[1:, 0];   base[1:, 0] = ie / ie.mean() * 0.19
    ii = mouse[1:, 1:];  base[1:, 1:] = ii / ii.mean() * 0.14
    layer = np.array([[1.4, 0.15, 0.1, 0.1, 0.1],
                      [0.45, 1.6, 0.3, 0.5, 0.1],
                      [0.1, 0.1, 0.5, 0.6, 0.3],
                      [0.1, 0.2, 0.6, 0.8, 0.3],
                      [0.1, 0.1, 0.3, 0.5, 0.6]])
    return base, layer


def build_network(P, rng):
    layer = np.repeat(np.arange(5), P['layerN'])
    N = layer.size
    typ = np.zeros(N, int)
    pos = 0
    for l in range(5):
        cum = np.round(np.concatenate([[0], np.cumsum(P['typeFrac'][l])]) * P['layerN'][l]).astype(int)
        typ[pos:pos + P['layerN'][l]] = np.repeat(np.arange(4), np.diff(cum))
        pos += P['layerN'][l]
    x = rng.random(N) * P['L']
    y = rng.random(N) * P['L']
    edges = np.concatenate([[0], np.cumsum(P['layerFrac'])]) * P['thick']
    z = edges[layer] + rng.random(N) * (edges[layer + 1] - edges[layer])
    base, lay = conn_tables()
    pmax = base[typ[None, :], typ[:, None]] * lay[layer[:, None], layer[None, :]]       # [post, pre]
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    s = P['connScale']
    g1 = np.exp(-d ** 2 / (2 * (P['sigmaC'] * s) ** 2))
    g2 = np.exp(-d ** 2 / (2 * (P['sigmaS'] * s) ** 2))
    pc = pmax * np.clip((g1 - P['wS'] * g2) / (1 - P['wS']), 0, None)                   # difference of Gaussians
    np.fill_diagonal(pc, 0)
    c = P['targetInDeg'] / max(pc.sum() / N, 1e-12)                                      # amplitude -> target in-degree
    pc = np.clip(pc * c, 0, 1)
    A = rng.random((N, N)) < pc                                                          # A[i, j]: j -> i
    pe = (typ[None, :] == 0)
    po = (typ[:, None] == 0)
    W = (np.where(pe & po, P['wEE'], 0) + np.where(pe & ~po, P['wEI'], 0) +
         np.where(~pe & po, P['wIE'], 0) + np.where(~pe & ~po, P['wII'], 0))
    return dict(N=N, layer=layer, type=typ, x=x, y=y, z=z, A=A, WE=A * W * pe, WI=A * W * (~pe), connAmp=c)


def na_gates(V, VT, dVa, dVi):
    Vm = V - dVa - VT
    Vh = V - dVi - VT
    am = 0.32 * vtrap(-(Vm - 13), 4)
    bm = 0.28 * vtrap(Vm - 40, 5)
    ah = 0.128 * np.exp(-(Vh - 17) / 18)
    bh = 4 / (1 + np.exp(-(Vh - 40) / 5))
    return am / (am + bm), 1 / (am + bm), ah / (ah + bh), 1 / (ah + bh)


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True, inline='always')
def _vtrap(x, y):
    z = x / y
    if abs(z) < 1e-6:
        return y
    return x / math.expm1(z)


@njit(cache=True, nogil=True)          # nogil: the GUI stays responsive while this runs
def _kernel(it0, it1, I, S,
            V, Nai, Ki, Ko_i, m, h, n, p, u, gE, gI, gIn, xres, Racc, rRest, rCnt, srcRest,
            K, Bf, tcross, Vrec, Korec, spkc, Ksnap, tSnap,
            VT, gKb, gMb, tauMax, gNaP, Udep, wIn, Idc, lamIn, ix, iy,
            GNa, dVa, dVi, tauInact, recS, WE, WI, Wn, trig, gKlA, gNalA, gClA, EClA, gTA, VxA):
    """Advance the model from step it0+1 to it1 (inclusive). All state arrays are
    updated in place. Same equations and update order as the original numpy loop."""
    nSet, nSim, nK, recN, nRec, snapN, nSnap, NG, nInOn, nInOff = (
        I[0], I[1], I[2], I[3], I[4], I[5], I[6], I[7], I[8], I[9])
    (dt, Nao, Nai0, Ki0, Cm, gNal, gKl, gCl, ECl, Eampa, Egaba, pumpRho, cI, cE, Thom,
     spkThr, napV12, napK, lateF, dE, dI, dIn, tauRec, pbg, bgW, dtK, D, dx, K0, Vup,
     Kmup, tauBath, k1, k2, Bmax, thr, bolus, ECa) = (
        S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7], S[8], S[9], S[10], S[11], S[12], S[13],
        S[14], S[15], S[16], S[17], S[18], S[19], S[20], S[21], S[22], S[23], S[24], S[25],
        S[26], S[27], S[28], S[29], S[30], S[31], S[32], S[33], S[34], S[35], S[36], S[37])
    N = V.shape[0]
    NC = GNa.shape[1]
    spk = np.zeros(N, np.bool_)
    rN = np.empty(N)
    Kn = np.empty((NG, NG))
    for it in range(it0 + 1, it1 + 1):
        is_ = it - nSet
        settle = is_ <= 0
        inOn = (nInOn < is_) and (is_ <= nInOff)
        anyspk = False
        for i in range(N):
            v = V[i]
            ENa = RTF * math.log(Nao / Nai[i])
            EK = RTF * math.log(Ko_i[i] / Ki[i])
            gNa_ = 0.0
            for c in range(NC):
                Vm = v - dVa[i, c] - VT[i]
                Vh = v - dVi[i, c] - VT[i]
                am = 0.32 * _vtrap(-(Vm - 13.0), 4.0)
                bm = 0.28 * _vtrap(Vm - 40.0, 5.0)
                ah = 0.128 * math.exp(-(Vh - 17.0) / 18.0)
                bh = 4.0 / (1.0 + math.exp(-(Vh - 40.0) / 5.0))
                minf = am / (am + bm); tm = 1.0 / (am + bm)
                hinf = ah / (ah + bh); th = 1.0 / (ah + bh)
                if h[i, c] < hinf:
                    th = th / recS[i, c]
                else:
                    th = th * tauInact[i, c]
                m[i, c] = minf + (m[i, c] - minf) * math.exp(-dt / tm)
                h[i, c] = hinf + (h[i, c] - hinf) * math.exp(-dt / th)
                he = h[i, c]
                if c == 2:
                    he = he + lateF * (1.0 - he)
                gNa_ += GNa[i, c] * m[i, c] ** 3 * he
            Vn_ = v - VT[i]
            an = 0.032 * _vtrap(-(Vn_ - 15.0), 5.0)
            bn = 0.5 * math.exp(-(Vn_ - 10.0) / 40.0)
            ninf = an / (an + bn)
            n[i] = ninf + (n[i] - ninf) * math.exp(-dt * (an + bn))
            pinf = 1.0 / (1.0 + math.exp(-(v + 35.0) / 10.0))
            tp = tauMax[i] / (3.3 * math.exp((v + 35.0) / 20.0) + math.exp(-(v + 35.0) / 20.0))
            p[i] = pinf + (p[i] - pinf) * math.exp(-dt / tp)
            mp = 1.0 / (1.0 + math.exp(-(v + napV12) / napK))
            gca = 0.0                                                   # Pospischil IT (LTS) [P]
            if gTA[i] > 0.0:
                vx = v + VxA[i]
                sinf = 1.0 / (1.0 + math.exp(-(vx + 57.0) / 6.2))
                uinf = 1.0 / (1.0 + math.exp((vx + 81.0) / 4.0))
                tu = (30.8 + (211.4 + math.exp((vx + 113.2) / 5.0)) / (1.0 + math.exp((vx + 84.0) / 3.2))) / 3.7
                u[i] = uinf + (u[i] - uinf) * math.exp(-dt / tu)
                gca = gTA[i] * sinf * sinf * u[i]

            gNa_ += gNaP[i] * mp + gNalA[i]
            gK_ = gKb[i] * n[i] ** 4 + gMb[i] * p[i] + gKlA[i]
            gtot = gNa_ + gK_ + gClA[i] + gca + gE[i] + gI[i] + gIn[i]
            Esum = gNa_ * ENa + gK_ * EK + gClA[i] * EClA[i] + gca * ECa + (gE[i] + gIn[i]) * Eampa + gI[i] * Egaba
            if inOn:
                Esum += Idc[i]
            Ip = pumpRho / (1.0 + math.exp((25.0 - Nai[i]) / 3.0)) / (1.0 + math.exp(3.5 - Ko_i[i]))
            INa = gNa_ * (v - ENa); IK = gK_ * (v - EK)
            Nai[i] = Nai[i] + dt * (-(INa + 3.0 * Ip) * cI - (Nai[i] - Nai0) / Thom)
            Ki[i] = Ki[i] + dt * (-(IK - 2.0 * Ip) * cI - (Ki[i] - Ki0) / Thom)
            Racc[i] += (IK - 2.0 * Ip) * cE
            vnew = (v + dt / Cm * (Esum - Ip)) / (1.0 + dt / Cm * gtot)       # semi-implicit
            s_ = (v < spkThr) and (vnew >= spkThr)
            spk[i] = s_
            if s_:
                anyspk = True
            V[i] = vnew

        # synapses: decay, depression recovery, spike-triggered increments
        for i in range(N):
            gE[i] *= dE; gI[i] *= dI
            xres[i] += dt * (1.0 - xres[i]) / tauRec
        if anyspk:
            for j in range(N):
                if spk[j]:
                    sx = xres[j]
                    for i in range(N):
                        gE[i] += WE[i, j] * sx
                        gI[i] += WI[i, j] * sx
            for j in range(N):
                if spk[j]:
                    xres[j] *= (1.0 - Udep[j])
        if not settle:
            for i in range(N):
                if np.random.random() < pbg:
                    gE[i] += bgW
        for i in range(N):
            gIn[i] *= dIn
        if inOn:
            for i in range(N):
                if lamIn[i] > 0:
                    gIn[i] += wIn[i] * np.random.poisson(lamIn[i])

        # extracellular K+ field, every nK steps
        if it % nK == 0:
            for i in range(N):
                rN[i] = Racc[i] / nK
                Racc[i] = 0.0
            if settle:
                if it > 0.7 * nSet:
                    for i in range(N):
                        rRest[i] += rN[i]
                    rCnt[0] += 1
                if it == nSet:
                    cnt = max(rCnt[0], 1)
                    for g in range(NG * NG):
                        acc = 0.0
                        for i in range(N):
                            acc += Wn[g, i] * rRest[i] / cnt
                        srcRest[g] = acc
                    for a in range(NG):
                        for b in range(NG):
                            if trig[a, b] and K[a, b] < bolus:
                                K[a, b] = bolus                 # one-off K+ perturbation
            else:
                t_s = is_ * dt / 1000.0
                for a in range(NG):
                    for b in range(NG):
                        g = a * NG + b
                        src = -srcRest[g]
                        for i in range(N):
                            src += Wn[g, i] * rN[i]
                        kc = K[a, b]
                        up_ = K[a - 1, b] if a > 0 else kc          # edge padding = no-flux
                        dn_ = K[a + 1, b] if a < NG - 1 else kc
                        lf_ = K[a, b - 1] if b > 0 else kc
                        rt_ = K[a, b + 1] if b < NG - 1 else kc
                        lap = (up_ + dn_ + lf_ + rt_ - 4.0 * kc) / (dx * dx)
                        ex = kc - K0
                        if ex < 0.0:
                            ex = 0.0
                        upt = Vup * ex * ex / (Kmup * Kmup + ex * ex)
                        Kn[a, b] = kc + dtK * (D * lap + src - upt - (kc - K0) / tauBath)
                for a in range(NG):
                    for b in range(NG):
                        kv = Kn[a, b]
                        dB = (k1 * kv * (Bmax - Bf[a, b]) - k2 * Bf[a, b]) * dtK
                        kv = kv - dB
                        Bf[a, b] += dB
                        if kv < 0.5:
                            kv = 0.5
                        K[a, b] = kv
                        if np.isnan(tcross[a, b]) and kv > thr:
                            tcross[a, b] = t_s
                for i in range(N):
                    Ko_i[i] = K[iy[i], ix[i]]

        # recording
        if not settle:
            if is_ % recN == 0 and is_ // recN <= nRec:
                r = is_ // recN - 1
                for i in range(N):
                    Vrec[i, r] = V[i]; Korec[i, r] = Ko_i[i]
            b_ = (is_ - 1) // recN
            if b_ < nRec and anyspk:
                for i in range(N):
                    if spk[i]:
                        spkc[i, b_] += 1
            if is_ % snapN == 0 and is_ // snapN <= nSnap:
                s = is_ // snapN - 1
                for a in range(NG):
                    for b in range(NG):
                        Ksnap[s, a, b] = K[a, b]
                tSnap[s] = is_ * dt / 1000.0


def run_model(P, label='run', progress=None, monitor=None):
    """Simulate one variant. progress(frac) is called about once per simulated second
    and may raise Cancelled. The time loop runs in the numba-compiled _kernel."""
    rng = np.random.default_rng(int(P['seed']))
    net = build_network(P, rng)
    N = net['N']; ty = net['type']; ly = net['layer']
    dt = P['dt']; nK = int(round(P['dtK'] / dt))
    nSet = nK * int(round(P['tSettle'] * 1e3 / dt / nK))
    nSim = nK * int(round(P['T'] * 1e3 / dt / nK))
    recN = int(round(P['recDt'] / dt)); nRec = nSim // recN
    snapN = int(round(P['snapDt'] / dt)); nSnap = nSim // snapN
    k = P['k']; NG = int(k['NG']); dx = P['L'] / NG
    f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)

    gNaTot = P['gNa'][ty]; VT = P['VT'][ty]
    f = np.minimum(1, P['scn5aFrac'][ty] * P['scn5aLayerW'][ly] * P['scn5aScale'])
    mf = P['mutFrac']; mu = P['mut']
    GNa = np.stack([(1 - f) * gNaTot, f * (1 - mf) * gNaTot, f * mf * gNaTot * mu['peakScale']], 1)
    dVa = np.zeros((N, 3)); dVi = np.zeros((N, 3))
    dVa[:, 1] = P['nav15_dVact']; dVi[:, 1] = P['nav15_dVinact']
    dVa[:, 2] = P['nav15_dVact'] + mu['dVact']; dVi[:, 2] = P['nav15_dVinact'] + mu['dVinact']
    tauInact = np.ones((N, 3)); tauInact[:, 2] = mu['tauInactScale']
    recS = np.ones((N, 3)); recS[:, 2] = mu['recScale']
    VT3 = np.repeat(VT[:, None], 3, 1)

    xc = (np.arange(NG) + 0.5) * dx
    XX, YY = np.meshgrid(xc, xc)
    d2 = (XX.ravel()[:, None] - net['x'][None, :]) ** 2 + (YY.ravel()[:, None] - net['y'][None, :]) ** 2
    Wk = np.exp(-d2 / (2 * k['sigma'] ** 2)); Wn = Wk / Wk.sum(1, keepdims=True)
    ix = np.clip((net['x'] // dx).astype(np.int64), 0, NG - 1)
    iy = np.clip((net['y'] // dx).astype(np.int64), 0, NG - 1)
    K = np.full((NG, NG), float(k['K0']))
    B0 = k['k1'] * k['K0'] * k['Bmax'] / (k['k1'] * k['K0'] + k['k2'])
    Bf = np.full((NG, NG), float(B0))
    trig = ((XX - k['trigX']) ** 2 + (YY - k['trigY']) ** 2) <= k['trigR'] ** 2
    tcross = np.full((NG, NG), np.nan)

    V = np.full(N, float(P['Vinit'])); Nai = np.full(N, float(P['Nai0'])); Ki = np.full(N, float(P['Ki0']))
    Ko_i = np.full(N, float(k['K0']))
    minf, _, hinf, _ = na_gates(np.repeat(V[:, None], 3, 1), VT3, dVa, dVi)
    m = f64(minf); h = f64(hinf)
    Vn_ = V - VT
    an = 0.032 * vtrap(-(Vn_ - 15), 5); bn = 0.5 * np.exp(-(Vn_ - 10) / 40); n = f64(an / (an + bn))
    p = f64(1 / (1 + np.exp(-(V + 35) / 10)))
    u = f64(1 / (1 + np.exp((V + P['Vx'][ty] + 81) / 4)))
    # Pospischil leak per type, split in the original proportions; fixed part reversal so the
    # total reverses at Eleak at the initial concentrations (see header)
    tot = P['gKl'] + P['gNal'] + P['gCl']
    gl = P['gleak'][ty]
    gKlA = gl * P['gKl'] / tot; gNalA = gl * P['gNal'] / tot; gClA = gl * P['gCl'] / tot
    EK0 = RTF * np.log(k['K0'] / P['Ki0']); ENa0 = RTF * np.log(P['Nao'] / P['Nai0'])
    EClA = (gl * P['Eleak'][ty] - gKlA * EK0 - gNalA * ENa0) / gClA
    Udep = np.where(ty == 0, P['Udep'][0], P['Udep'][1])
    # external Poisson input (per cell, independent); nS -> mS/cm2 and nA -> uA/cm2 via area
    inp = P['inp']
    area = np.pi * (P['cellD'][ty] * 1e-4) ** 2                       # cm2 (cylinder side, L = d)
    tgt = P['inLayerW'][ly] * P['inTypeW'][ty]                         # per-cell input weight
    wIn = inp['w'] * 1e-6 / area * tgt                                 # mS/cm2 per event
    Idc = inp['dc'] * 1e-3 / area * tgt                                # uA/cm2
    lamIn = inp['rate'] * dt / 1000 * (tgt > 0)                        # expected events per step
    nInOn = int(round(inp['start'] * 1e3 / dt)); nInOff = int(round(inp['stop'] * 1e3 / dt))

    I = np.array([nSet, nSim, nK, recN, nRec, snapN, nSnap, NG, nInOn, nInOff], np.int64)
    S = f64([dt, P['Nao'], P['Nai0'], P['Ki0'], P['Cm'], P['gNal'], P['gKl'], P['gCl'], P['ECl'],
             P['Eampa'], P['Egaba'], P['pumpRho'], P['SVi'] / F / 1000,
             P['SVi'] * (1 - P['alpha']) / P['alpha'] / F / 1000, P['homTau'] * 1e3,
             P['spkThr'], P['napV12'], P['napK'], mu['lateFrac'],
             np.exp(-dt / P['synTauE']), np.exp(-dt / P['synTauI']), np.exp(-dt / inp['tau']),
             P['tauRec'], P['bgRate'] * dt / 1000, P['bgW'], P['dtK'], k['D'], dx, k['K0'], k['Vup'],
             k['Kmup'], k['tauBath'], k['k1'], k['k2'], k['Bmax'], k['thr'], k['bolus'], P['ECa']])
    st = [V, Nai, Ki, Ko_i, m, h, n, p, u, np.zeros(N), np.zeros(N), np.zeros(N), np.ones(N),
          np.zeros(N), np.zeros(N), np.zeros(1, np.int64), np.zeros(NG * NG), K, Bf, tcross]
    Vrec = np.zeros((N, nRec), np.float32); Korec = np.zeros((N, nRec), np.float32)
    spkc = np.zeros((N, nRec), np.uint16)
    Ksnap = np.zeros((nSnap, NG, NG), np.float32); tSnap = np.zeros(nSnap)
    cell = [f64(VT), f64(P['gK'][ty]), f64(P['gM'][ty]), f64(P['tauMax'][ty]),
            f64(P['gNaP'][ty] * P['layerNaPW'][ly]), f64(Udep), f64(wIn), f64(Idc), f64(lamIn), ix, iy,
            f64(GNa), f64(dVa), f64(dVi), f64(tauInact), f64(recS),
            f64(net['WE']), f64(net['WI']), f64(Wn), np.ascontiguousarray(trig),
            f64(gKlA), f64(gNalA), f64(gClA), f64(EClA), f64(P['gT'][ty]), f64(P['Vx'][ty])]

    _seed(int(P['seed']))                                  # numba RNG: Poisson input, background
    report = int(round(1e3 / dt))                          # progress / cancel check every simulated second
    nTot = nSet + nSim
    it = 0
    while it < nTot:
        it1 = min(nTot, it + report)
        _kernel(it, it1, I, S, *st, Vrec, Korec, spkc, Ksnap, tSnap, *cell)
        it = it1
        if progress is not None and it > nSet:
            progress((it - nSet) / nSim)
        if monitor is not None and it > nSet:                # diagnostics: live state once per simulated second
            monitor((it - nSet) * dt / 1000, dict(zip(['V', 'Nai', 'Ki', 'Ko_i', 'm', 'h', 'n', 'p', 'u', 'gE', 'gI', 'gIn',
                                                     'xres', 'Racc', 'rRest', 'rCnt', 'srcRest', 'K', 'Bf', 'tcross'], st)),
                    dict(net=net, ix=ix, iy=iy, Wn=Wn, GNa=GNa, xc=xc))

    r = np.hypot(XX - k['trigX'], YY - k['trigY'])
    ok = ~np.isnan(tcross) & (r > k['trigR'] + 0.1)
    speed = np.nan
    if ok.sum() >= 10:
        speed = np.polyfit(tcross[ok], r[ok], 1)[0] * 60                       # mm/s -> mm/min
    t = np.arange(1, nRec + 1) * P['recDt'] / 1000
    w = max(1, int(round(1000 / P['recDt'])))
    onset = np.full(N, np.nan)
    for i in range(N):                                                         # sustained depolarisation (1 s mean > -40 mV)
        sm = np.convolve(np.pad(Vrec[i].astype(float), (w // 2, w - w // 2 - 1), mode='edge'), np.ones(w) / w, 'valid')
        j = np.where(sm > -40)[0]
        if j.size:
            onset[i] = t[j[0]]
    rate = spkc.sum(1) / P['T']                                                # Hz over the whole run
    rateLT = np.full((5, 4), np.nan)
    for l in range(5):
        for c in range(4):
            sel = (ly == l) & (ty == c)
            if sel.any():
                rateLT[l, c] = rate[sel].mean()
    return dict(label=label, net=net, V=Vrec, Ko=Korec, spk=spkc, Ksnap=Ksnap, tSnap=tSnap,
                tcross=tcross, speed=speed, nfront=int(ok.sum()), xc=xc, t=t, onset=onset,
                frontR=r[ok], frontT=tcross[ok], rate=rate, rateLT=rateLT, P=P)


# =============================================================================
#  PROCESS-POOL ENTRY POINTS (one variant per worker process)
# =============================================================================
_PROG = None; _CANCEL = None


def pool_init(prog, cancel):
    """Runs once in each worker process: shared progress array and cancel event."""
    global _PROG, _CANCEL
    _PROG, _CANCEL = prog, cancel


def warmup():
    """Compile (or load from cache) the numba kernel with a tiny run."""
    P = default_params()
    P.update(T=0.02, tSettle=0.01, recDt=10.0, snapDt=10.0, layerN=np.array([2, 2, 2, 2, 2]))
    P['k']['NG'] = 8
    run_model(P, 'warmup')


def run_job(i, label, P):
    def cb(frac):
        if _CANCEL is not None and _CANCEL.is_set():
            raise Cancelled()
        if _PROG is not None:
            _PROG[i] = frac
    out = run_model(P, label, cb)
    if _PROG is not None:
        _PROG[i] = 1.0
    return out
