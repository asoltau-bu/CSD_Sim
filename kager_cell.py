"""
kager_cell.py - Kager, Wadman & Somjen (2000) J Neurophysiol 84:495-512 neuron model.

A reduced (soma + one lumped dendrite) version of the KWS model neuron, with every
mechanism of the paper: GHK currents INa,T, INa,P, IK,DR, IK,A, INMDA, Na/K leaks and
a fixed leak, Na/K pump, ion accumulation in each compartment and in its own
interstitial space (ISVF 15% of cell volume), and the [K+]o-dependent glial buffer.

Used by kager_script.py / kager_gui.py (single neuron) and csd_model.py (network).

Page references are to the paper (p. 496-500 = METHODS). Things the paper does not
state, and how they were filled in:
  [GHK]  The paper writes each active current as gmax (S/cm2) x gates x GHK(Ci, Co, V)
         (p. 496) but not the units of GHK. Two readings are implemented (ghkMode):
         'physical' (default): GHK as printed, V z a F P0 (Ci - Co e^-aV)/(1 - e^-aV),
           with gmax as the permeability (NEURON convention); in uA/cm2,
           I = gmax[1e-3 units] x F/(1000 RT/F) x GHK(V, Ci, Co). Gives normal spikes,
           resting input resistance in the paper's range, and K+ release per spike
           consistent with Fig. 3 (EK reaches the spike foot after a few spikes).
         'neuron': GHK / [ion]o in mV (the common NEURON .mod idiom), so S/cm2 x mV is a
           current. With the printed gmax values INa,T is then too weak to fire.
         Leaks are Ohmic in both, as printed: Ileak,Na = g (V - ENa), Ileak,K = g (V - EK).
         VALIDATION (kager_script.py): with 'physical' the reduced cell reproduces the
         paper's rest, input resistance and spike-driven K+ rise, but after the Fig. 3
         pulse it stays in an afterdischarge / depolarised state (the paper reports this
         only with a weakened pump, Fig. 4). The cause is the dendritic INa,P relative to
         the K currents at about -50 mV. A full reproduction needs the paper's code or
         morphology; ghkScale, Rc and the gNa,P factor are the calibration handles.
  [LEAK] With Ohmic leaks the printed values (2e-5, 7e-5 S/cm2) and Imax (0.013
         mA/cm2) do not balance at -70 mV (the pump would need ~0.030). The paper says
         that before each trial "the leak conductances and the pump maximal turnover
         rate were set to achieve a stable membrane potential" (p. 500); by default the
         two leaks are therefore solved per compartment so that Imax = 0.013 balances
         them at -70 mV (leakMode 'balance'); leakMode 'paper' uses the printed leaks.
  [MORPH] The paper used a 201-compartment reconstructed CA1 cell (n408). Here the
         dendrites are lumped into one compartment with the paper's total dendritic
         surface and volume (Table 1), coupled to the soma by Rc (fitted, not given).
  [FIX]  Location of the 20e-5 S/cm2 fixed leak is not stated; soma only (see [GHK]).
  [SD]   "gNa,P was increased" for the SD runs (p. 501) by an unstated amount; the
         presets use x3 (a placeholder, see PRESETS).
  [FIG8] Fig. 8 lowers the glial-uptake "threshold" from 10 to 8 mM, while the buffer
         equation has 15 mM as its midpoint: implemented as a -2 mM shift of that midpoint.
"""
import math
import numpy as np
from numba import njit

RTF = 26.7           # RT/F in mV at 37 C (paper: 37 C; EK -97, ENa +71 at rest, p. 500)
F = 96485.0

# ---- geometry, Table 1 (um2, um3) ---------------------------------------------
SOMA_AREA = 1586.0
SOMA_VOL = 2160.0
DEND_AREA = 16408.0 + 10324.0       # apical + basal
DEND_VOL = 3852.0 + 1762.0


def default_cell():
    """All parameters of the single neuron. Units: mS/cm2, uA/cm2, mM, ms, mV, nA, MOhm.
    Two-element arrays are [soma, dendrite]."""
    return dict(
        Cm=0.75,                                     # uF/cm2, p. 496
        area=np.array([SOMA_AREA, DEND_AREA]),       # um2, Table 1
        vol=np.array([SOMA_VOL, DEND_VOL]),          # um3, Table 1
        Rc=20.0,                                     # MOhm soma-dendrite coupling [MORPH, fitted]
        ISVF=0.15,                                   # Vol_extra / Vol_intra, p. 499
        # conductances (mS/cm2 = 1e-3 S/cm2): paper values x 1e3
        gNaT=np.array([1.0, 0.0]),                   # 100e-5 S/cm2, soma only (p. 496-497)
        gNaP=np.array([0.02, 0.02]),                 # 2e-5, soma + dendrites (p. 498)
        gKDR=np.array([1.0, 1.0]),                   # 100e-5, all compartments (p. 498)
        gKA=np.array([0.1, 0.1]),                    # 10e-5, all compartments (p. 498)
        gNMDA=np.array([0.0, 0.0]),                  # 10e-5 in dendrites for the SD runs (p. 499, 501)
        gNaL=np.array([0.02, 0.02]),                 # Na leak 2e-5 (p. 496)
        gKL=np.array([0.07, 0.07]),                  # K leak 7e-5 (p. 496)
        gFix=np.array([0.2, 0.0]),                   # fixed leak 20e-5, E = -70 mV [FIX]
        EFix=-70.0,
        Mg=1.2,                                      # mM, p. 499
        nmda=dict(tauAct=2.0, Kha=13.5, Ksa=1.42, tauDes=2000.0, Khi=6.75, Ksi=0.71),
        Imax=13.0,                                   # pump, 0.013 mA/cm2 = 13 uA/cm2 (p. 500)
        pumpScale=1.0,                               # applied AFTER the leaks are balanced (Fig. 4: 0.56)
        KmK=3.5, KmNa=10.0,                          # mM (p. 500)
        Btot=500.0, kb1=0.0008, kb2=0.0008, Kth=15.0, Kslope=1.09,   # glial buffer (p. 500)
        Ko0=3.5, Ki0=133.5, Nao0=140.0, Nai0=10.0,   # mM, RESULTS p. 500 (METHODS: 3/130, 130/10)
        Vrest=-70.0,
        ghkMode='physical',                          # [GHK] 'physical' or 'neuron' (GHK/[ion]o)
        ghkScale=1.0,                                # [GHK] multiplier (1 = as printed)
        leakMode='balance',                          # [LEAK] 'balance' or 'paper'
        # stimulus to the soma (as the paper's sharp electrode)
        stimAmp=0.1, stimStart=100.0, stimDur=200.0, # nA, ms, ms
        # SCN5A-type pool inside INa,T (soma): share f, of which mutFrac is mutant
        scn5a=0.0, mutFrac=0.0,
        mut=dict(peakScale=1., dVact=0., dVinact=0., tauInactScale=1., lateFrac=0., recScale=1.),
        nav15_dVact=0.0, nav15_dVinact=0.0,
        # numerics
        dt=0.025, T=30000.0, tSettle=2000.0, recDt=1.0,
    )


# =============================================================================
#  RATE FUNCTIONS (exactly as printed, p. 497-499; V in mV, rates in 1/ms)
# =============================================================================
@njit(cache=True, inline='always')
def _xexp(x, y):
    """x / (exp(x / y) - 1) with the removable singularity at x = 0."""
    z = x / y
    if abs(z) < 1e-6:
        return y * (1.0 - z / 2.0)
    return x / math.expm1(z)


@njit(cache=True)
def nat_rates(V):
    # am = 0.32 (-V - 51.9) / (exp(-(0.25 V + 12.975)) - 1);  bm = 0.28 (V + 24.89) / (exp(0.2 V + 4.978) - 1)
    am = 0.32 * _xexp(-V - 51.9, 4.0)
    bm = 0.28 * _xexp(V + 24.89, 5.0)
    ah = 0.128 * math.exp(-(0.056 * V + 2.94))
    bh = 4.0 / (1.0 + math.exp(-(0.2 * V + 6.0)))
    return am, bm, ah, bh


@njit(cache=True)
def nap_rates(V):
    minf = 1.0 / (1.0 + math.exp(-(0.143 * V + 5.67)))
    ah = 5.12e-8 * math.exp(-(0.056 * V + 2.94))
    bh = 1.6e-6 / (1.0 + math.exp(-(0.2 * V + 8.0)))
    return minf, 6.0, ah, bh                        # tau_activation 6 ms


@njit(cache=True)
def kdr_rates(V):
    an = 0.016 * _xexp(-V - 34.9, 5.0)
    bn = 0.25 * math.exp(-(0.025 * V + 1.25))
    return an, bn


@njit(cache=True)
def ka_rates(V):
    am = 0.02 * _xexp(-V - 56.9, 10.0)
    bm = 0.0175 * _xexp(V + 29.9, 10.0)
    ah = 0.016 * math.exp(-(0.056 * V + 4.61))
    bh = 0.5 / (1.0 + math.exp(-(0.2 * V + 11.98)))
    return am, bm, ah, bh


@njit(cache=True)
def ghk(V, ci, co):
    """V (ci - co exp(-V/RTF)) / (1 - exp(-V/RTF))  [mV mM]; -> RTF (ci - co) at V = 0."""
    z = V / RTF
    if abs(z) < 1e-6:
        return RTF * (ci - co) * (1.0 + z / 2.0)
    e = math.exp(-z)
    return V * (ci - co * e) / (1.0 - e)


def ghk_np(V, ci, co):
    z = V / RTF
    return V * (ci - co * np.exp(-z)) / (1.0 - np.exp(-z))


def kappas(P):
    """[GHK] Scale factors passed to comp_step. ghkMode 'neuron': GHK / [ion]o (mV), so
    gmax (mS/cm2) x GHK is uA/cm2 (signalled by negative values). 'physical': gmax as a
    permeability, uA/cm2 per (gmax in 1e-3 units x mV mM) = F / (1000 RT/F)."""
    sc = P.get('ghkScale', 1.0)
    if P.get('ghkMode', 'physical') == 'neuron':
        return -sc, -sc
    k = F / (1000.0 * RTF) * sc
    return k, k


def rest_gates(V, P):
    """Steady-state gates at V and resting [K]o: [NaP m, NaP h, n, KA m, KA h, NMDA m, NMDA h]."""
    minf, _, ah, bh = nap_rates(V); an, bn = kdr_rates(V); am, bm, ah2, bh2 = ka_rates(V)
    nm = P['nmda']
    return np.array([minf, ah / (ah + bh), an / (an + bn), am / (am + bm), ah2 / (ah2 + bh2),
                     1 / (1 + math.exp((nm['Kha'] - P['Ko0']) / nm['Ksa'])),
                     1 / (1 + math.exp((P['Ko0'] - nm['Khi']) / nm['Ksi']))])


def leaks(P, gNaT=None, gNaP=None, gKDR=None, gKA=None, gNMDA=None, gFix=None):
    """Na and K leak conductances (arrays, one per compartment). leakMode 'balance' solves
    them so that at Vrest and resting concentrations Na and K fluxes are each zero with the
    pump at Imax ([LEAK]); 'paper' returns the printed values."""
    if P.get('leakMode', 'balance') == 'paper':
        return np.asarray(P['gNaL'], float), np.asarray(P['gKL'], float)
    gNaT = P['gNaT'] if gNaT is None else gNaT; gNaP = P['gNaP'] if gNaP is None else gNaP
    gKDR = P['gKDR'] if gKDR is None else gKDR; gKA = P['gKA'] if gKA is None else gKA
    gNMDA = P['gNMDA'] if gNMDA is None else gNMDA; gFix = P['gFix'] if gFix is None else gFix
    kK, kNa = kappas(P)
    V = P['Vrest']; nC = len(gKDR)
    gNaL = np.zeros(nC); gKL = np.zeros(nC); out = np.zeros(11); nm = P['nmda']
    EK = RTF * math.log(P['Ko0'] / P['Ki0']); ENa = RTF * math.log(P['Nao0'] / P['Nai0'])
    for c in range(nC):
        gate = rest_gates(V, P)
        am, bm, _, _ = nat_rates(V); _, _, ah, bh = nat_rates(V)
        natm = np.full(3, am / (am + bm)); nath = np.full(3, ah / (ah + bh))
        comp_step(V, 1e-12, P['Ko0'], P['Ki0'], P['Nao0'], P['Nai0'], gate, natm, nath,
                  np.array([gNaT[c], 0., 0.]), np.zeros(3), np.zeros(3), np.ones(3), np.ones(3), np.zeros(3),
                  gNaP[c], gKDR[c], gKA[c], gNMDA[c], 0.0, 0.0, gFix[c], P['EFix'], P['Mg'],
                  nm['tauAct'], nm['Kha'], nm['Ksa'], nm['tauDes'], nm['Khi'], nm['Ksi'],
                  kK, kNa, P['Imax'], P['KmK'], P['KmNa'], out)
        gNaL[c] = -out[3] / (V - ENa)            # out[3]: active Na + pump Na (leak excluded here)
        gKL[c] = -out[4] / (V - EK)
    if (gNaL < 0).any() or (gKL < 0).any():
        raise ValueError(f'No non-negative leaks balance the pump at rest (gNaL {gNaL}, gKL {gKL}); '
                         'lower Imax or use leakMode "paper".')
    return gNaL, gKL


def nat_pools(P, f, gNaT):
    """INa,T split into non-SCN5A, wild-type SCN5A and mutant SCN5A pools."""
    mu = P['mut']; mf = P['mutFrac']
    g = np.array([(1 - f) * gNaT, f * (1 - mf) * gNaT, f * mf * gNaT * mu['peakScale']])
    dVa = np.array([0., P['nav15_dVact'], P['nav15_dVact'] + mu['dVact']])
    dVi = np.array([0., P['nav15_dVinact'], P['nav15_dVinact'] + mu['dVinact']])
    tauI = np.array([1., 1., mu['tauInactScale']]); recS = np.array([1., 1., mu['recScale']])
    late = np.array([0., 0., mu['lateFrac']])
    return g, dVa, dVi, tauI, recS, late


# =============================================================================
#  ONE COMPARTMENT: currents and gate updates (shared with the network kernel)
# =============================================================================
@njit(cache=True)
def comp_step(V, dt, Ko, Ki, Nao, Nai, gate, natm, nath,
              gNaTp, dVa, dVi, tauI, recS, late,
              gNaP, gKDR, gKA, gNMDA, gNaL, gKL, gFix, EFix, Mg,
              tAct, Kha, Ksa, tDes, Khi, Ksi, kK, kNa, Imax, KmK, KmNa, out):
    """Advance gates of one compartment by dt (exponential Euler) and compute currents at V.
    gate = [NaP m, NaP h, KDR n, KA m, KA h, NMDA m, NMDA h]; natm/nath: INa,T pools.
    out <- [G_total (mS/cm2), sum G*E (uA/cm2), I_pump_net, INa_total, IK_total,
            INaT, INaP, IK(DR+A), INMDA, pump Na flux, pump K flux] (uA/cm2, outward +)."""
    if kNa < 0.0:                                     # NEURON idiom: GHK / [ion]o in mV (gmax in S/cm2)
        pNa = ghk(V, Nai, Nao) / Nao * (-kNa)
        pK = ghk(V, Ki, Ko) / Ko * (-kK)
    else:                                             # physical GHK, gmax as permeability
        pNa = ghk(V, Nai, Nao) * kNa
        pK = ghk(V, Ki, Ko) * kK
    EK = RTF * math.log(Ko / Ki); ENa = RTF * math.log(Nao / Nai)
    # INa,T pools (soma)
    iNaT = 0.0
    for c in range(gNaTp.shape[0]):
        if gNaTp[c] == 0.0:
            continue
        am, bm, ah, bh = nat_rates(V - dVa[c])
        _a, _b, ah, bh = nat_rates(V - dVi[c])
        tm = 1.0 / (am + bm); minf = am * tm
        th = 1.0 / (ah + bh); hinf = ah * th
        if nath[c] < hinf:
            th = th / recS[c]
        else:
            th = th * tauI[c]
        natm[c] = minf + (natm[c] - minf) * math.exp(-dt / tm)
        nath[c] = hinf + (nath[c] - hinf) * math.exp(-dt / th)
        he = nath[c] + late[c] * (1.0 - nath[c])
        iNaT += gNaTp[c] * natm[c] ** 3 * he * pNa
    # INa,P
    minf, tm, ah, bh = nap_rates(V)
    gate[0] = minf + (gate[0] - minf) * math.exp(-dt / tm)
    th = 1.0 / (ah + bh)
    gate[1] = ah * th + (gate[1] - ah * th) * math.exp(-dt / th)
    iNaP = gNaP * gate[0] ** 2 * gate[1] * pNa
    # IK,DR
    an, bn = kdr_rates(V)
    gate[2] = an / (an + bn) + (gate[2] - an / (an + bn)) * math.exp(-dt * (an + bn))
    iKDR = gKDR * gate[2] ** 2 * pK
    # IK,A
    am, bm, ah, bh = ka_rates(V)
    gate[3] = am / (am + bm) + (gate[3] - am / (am + bm)) * math.exp(-dt * (am + bm))
    gate[4] = ah / (ah + bh) + (gate[4] - ah / (ah + bh)) * math.exp(-dt * (ah + bh))
    iKA = gKA * gate[3] ** 2 * gate[4] * pK
    # INMDA: [K]o-gated "glutamate", Mg block (p. 499)
    iNMDA_Na = 0.0; iNMDA_K = 0.0
    if gNMDA > 0.0:
        minf = 1.0 / (1.0 + math.exp((Kha - Ko) / Ksa))
        hinf = 1.0 / (1.0 + math.exp((Ko - Khi) / Ksi))
        gate[5] = minf + (gate[5] - minf) * math.exp(-dt / tAct)
        gate[6] = hinf + (gate[6] - hinf) * math.exp(-dt / tDes)
        blk = 1.0 + 0.33 * Mg * math.exp(-(0.07 * V + 0.7))
        iNMDA_Na = gNMDA * gate[5] * gate[6] * pNa / blk
        iNMDA_K = gNMDA * gate[5] * gate[6] * pK / blk
    # leaks
    iNaL = gNaL * (V - ENa); iKL = gKL * (V - EK); iFix = gFix * (V - EFix)   # Ohmic (p. 496)
    # pump (p. 500)
    A = (1.0 + KmK / Ko) ** -2 * (1.0 + KmNa / Nai) ** -3
    pumpNa = 3.0 * Imax * A; pumpK = -2.0 * Imax * A
    INa = iNaT + iNaP + iNMDA_Na + iNaL
    IK = iKDR + iKA + iNMDA_K + iKL
    # chord conductances for the semi-implicit voltage step: I_ion(V) = G V - GE exactly at
    # this V (a GHK current is zero at its reversal potential, so G = 0 there loses nothing)
    dNa = V - ENa; dK = V - EK
    GNa = INa / dNa if abs(dNa) > 1e-9 else 0.0
    GK = IK / dK if abs(dK) > 1e-9 else 0.0
    out[0] = GNa + GK + gFix
    out[1] = GNa * ENa + GK * EK + gFix * EFix
    out[2] = pumpNa + pumpK
    out[3] = INa + pumpNa
    out[4] = IK + pumpK
    out[5] = iNaT; out[6] = iNaP; out[7] = iKDR + iKA; out[8] = iNMDA_Na + iNMDA_K
    out[9] = pumpNa; out[10] = pumpK


@njit(cache=True)
def buffer_step(Ko, KB, dt, Btot, k1, k2max, Kth, Ksl):
    """Glial buffer K + B <-> KB, forward k2([K]o), backward k1 (p. 500). Returns new Ko, KB."""
    k2 = k2max / (1.0 + math.exp((Ko - Kth) / (-Ksl)))
    d = (k2 * Ko * (Btot - KB) - k1 * KB) * dt
    return Ko - d, KB + d


def buffer_eq(Ko, P):
    k2 = P['kb2'] / (1 + np.exp((Ko - P['Kth']) / -P['Kslope']))
    r = k2 * Ko / P['kb1']
    return P['Btot'] * r / (1 + r)


# =============================================================================
#  SINGLE NEURON (soma + dendrite, each with its own interstitial space)
# =============================================================================
@njit(cache=True)
def _cell_kernel(nSteps, nSet, recN, dt, Cs, Cd, gc, As, Ad, rho, ISVF, stim0, stim1, stimI,
                 V, Ko, Ki, Nao, Nai, KB, gate, natm, nath,
                 gNaTp, dVa, dVi, tauI, recS, late, gNaP, gKDR, gKA, gNMDA, gNaL, gKL, gFix,
                 EFix, Mg, nm, kK, kNa, Imax, KmK, KmNa, Btot, k1, k2, Kth, Ksl, rec):
    out = np.zeros(11)
    G = np.zeros(2); GE = np.zeros(2); J = np.zeros(2)
    curs = np.zeros((2, 11))
    noNaT = np.zeros_like(gNaTp)                            # INa,T is somatic only
    nRec = rec.shape[1]
    for it in range(1, nSteps + 1):
        t = (it - nSet) * dt
        for c in range(2):
            gT = noNaT
            if c == 0:
                gT = gNaTp
            comp_step(V[c], dt, Ko[c], Ki[c], Nao[c], Nai[c], gate[c], natm, nath,
                      gT, dVa, dVi, tauI, recS, late,
                      gNaP[c], gKDR[c], gKA[c], gNMDA[c], gNaL[c], gKL[c], gFix[c], EFix, Mg,
                      nm[0], nm[1], nm[2], nm[3], nm[4], nm[5], kK, kNa, Imax, KmK, KmNa, out)
            A = As if c == 0 else Ad
            G[c] = out[0] * A * 1e-5                        # mS/cm2 * um2 -> uS (1 um2 = 1e-8 cm2; mS->uS 1e3)
            GE[c] = out[1] * A * 1e-5                       # uA/cm2 * um2 -> nA
            J[c] = -out[2] * A * 1e-5
            for q in range(11):
                curs[c, q] = out[q]
            # concentrations: dC/dt = -I * (S/V) / F  (I outward +)
            fi = dt * rho[c] * 1e-3 / F
            Nai[c] -= out[3] * fi; Ki[c] -= out[4] * fi
            Nao[c] += out[3] * fi / ISVF; Ko[c] += out[4] * fi / ISVF
            Ko[c], KB[c] = buffer_step(Ko[c], KB[c], dt, Btot, k1, k2, Kth, Ksl)
        if stim0 <= t < stim1:
            J[0] += stimI
        # semi-implicit, coupled soma-dendrite voltage step (Cs, Cd in nF; G in uS)
        a11 = Cs / dt + G[0] + gc; a12 = -gc
        a22 = Cd / dt + G[1] + gc
        b1 = Cs / dt * V[0] + GE[0] + J[0]
        b2 = Cd / dt * V[1] + GE[1] + J[1]
        det = a11 * a22 - a12 * a12
        V[0] = (b1 * a22 - a12 * b2) / det
        V[1] = (a11 * b2 - a12 * b1) / det
        if it > nSet and (it - nSet) % recN == 0:
            r = (it - nSet) // recN - 1
            if r < nRec:
                for c in range(2):
                    o = c * 13
                    rec[o + 0, r] = V[c]; rec[o + 1, r] = Ko[c]; rec[o + 2, r] = Ki[c]
                    rec[o + 3, r] = Nao[c]; rec[o + 4, r] = Nai[c]; rec[o + 5, r] = KB[c]
                    rec[o + 6, r] = curs[c, 5]; rec[o + 7, r] = curs[c, 6]; rec[o + 8, r] = curs[c, 7]
                    rec[o + 9, r] = curs[c, 8]; rec[o + 10, r] = curs[c, 2]
                    rec[o + 11, r] = curs[c, 0]; rec[o + 12, r] = curs[c, 9]


REC_NAMES = ['V', 'Ko', 'Ki', 'Nao', 'Nai', 'KB', 'INaT', 'INaP', 'IK', 'INMDA', 'Ipump', 'Gm', 'pumpNa']


def run_cell(P, progress=None):
    """Simulate the single neuron. Returns dict of traces (time in s) for soma ('s') and dendrite ('d')."""
    kK, kNa = kappas(P)
    gNaL, gKL = leaks(P)
    gNaTp, dVa, dVi, tauI, recS, late = nat_pools(P, P['scn5a'], P['gNaT'][0])
    dt = P['dt']; nSet = int(round(P['tSettle'] / dt)); nSim = int(round(P['T'] / dt))
    recN = max(1, int(round(P['recDt'] / dt))); nRec = nSim // recN
    area = np.asarray(P['area'], float); vol = np.asarray(P['vol'], float)
    rho = area / vol * 1e4                                   # S/V in 1/cm
    Cs, Cd = P['Cm'] * area * 1e-8 * 1e3                     # nF (uF/cm2 * cm2 * 1e3)
    gc = 1.0 / P['Rc']                                       # uS
    V = np.full(2, float(P['Vrest'])); Ko = np.full(2, float(P['Ko0'])); Ki = np.full(2, float(P['Ki0']))
    Nao = np.full(2, float(P['Nao0'])); Nai = np.full(2, float(P['Nai0']))
    KB = np.full(2, float(buffer_eq(P['Ko0'], P)))
    gate = np.stack([rest_gates(V[0], P), rest_gates(V[1], P)])
    natm = np.zeros(3); nath = np.zeros(3)
    for c in range(3):
        am, bm, _, _ = nat_rates(V[0] - dVa[c]); _, _, ah, bh = nat_rates(V[0] - dVi[c])
        natm[c] = am / (am + bm); nath[c] = ah / (ah + bh)
    nm = P['nmda']
    nmv = np.array([nm['tauAct'], nm['Kha'], nm['Ksa'], nm['tauDes'], nm['Khi'], nm['Ksi']])
    rec = np.zeros((26, nRec), np.float32)
    f64 = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    _cell_kernel(nSet + nSim, nSet, recN, dt, Cs, Cd, gc, area[0], area[1], f64(rho), P['ISVF'],
                 P['stimStart'], P['stimStart'] + P['stimDur'], P['stimAmp'],
                 V, Ko, Ki, Nao, Nai, KB, gate, natm, nath,
                 f64(gNaTp), f64(dVa), f64(dVi), f64(tauI), f64(recS), f64(late),
                 f64(P['gNaP']), f64(P['gKDR']), f64(P['gKA']), f64(P['gNMDA']), f64(gNaL),
                 f64(gKL), f64(P['gFix']), P['EFix'], P['Mg'], nmv, kK, kNa, P['Imax'] * P.get('pumpScale', 1.0),
                 P['KmK'], P['KmNa'], P['Btot'], P['kb1'], P['kb2'], P['Kth'], P['Kslope'], rec)
    t = np.arange(1, nRec + 1) * recN * dt / 1000.0
    out = dict(t=t, P=P, gNaL=gNaL, gKL=gKL)
    for c, s in enumerate('sd'):
        for q, nmq in enumerate(REC_NAMES):
            out[nmq + s] = rec[c * 13 + q]
        out['EK' + s] = RTF * np.log(out['Ko' + s] / out['Ki' + s])
        out['ENa' + s] = RTF * np.log(out['Nao' + s] / out['Nai' + s])
    out['Rin_rest'] = input_resistance(P)
    return out


def input_resistance(P):
    """Resting input resistance at the soma (MOhm), from the slope of the resting I-V of each
    compartment (gates frozen at rest) and the soma-dendrite coupling."""
    kK, kNa = kappas(P)
    gNaL, gKL = leaks(P)
    V = P['Vrest']; out = np.zeros(11); nm = P['nmda']; Gs = []
    for c in range(2):
        g = np.zeros(2); dV = 0.01
        for j, vv in enumerate((V - dV, V + dV)):
            gate = rest_gates(V, P)
            am, bm, _, _ = nat_rates(V); _, _, ah, bh = nat_rates(V)
            natm = np.full(3, am / (am + bm)); nath = np.full(3, ah / (ah + bh))
            comp_step(vv, 1e-12, P['Ko0'], P['Ki0'], P['Nao0'], P['Nai0'], gate, natm, nath,
                      np.array([P['gNaT'][c], 0., 0.]), np.zeros(3), np.zeros(3), np.ones(3), np.ones(3), np.zeros(3),
                      P['gNaP'][c], P['gKDR'][c], P['gKA'][c], P['gNMDA'][c], gNaL[c], gKL[c],
                      P['gFix'][c], P['EFix'], P['Mg'], nm['tauAct'], nm['Kha'], nm['Ksa'], nm['tauDes'],
                      nm['Khi'], nm['Ksi'], kK, kNa, P['Imax'], P['KmK'], P['KmNa'], out)
            g[j] = out[0] * vv - out[1]                      # total ionic current (uA/cm2)
        Gs.append((g[1] - g[0]) / (2 * dV) * P['area'][c] * 1e-5)   # uS
    gc = 1 / P['Rc']
    return 1.0 / (Gs[0] + Gs[1] * gc / (Gs[1] + gc))


# =============================================================================
#  PAPER PROTOCOLS (presets). Each: (description, parameter changes, paper outcome)
# =============================================================================
def _sd(P):
    return dict(gNaP=np.asarray(P['gNaP']) * 3.0, gNMDA=np.array([0.0, 0.1]))


PRESETS = {
    'Fig 3: normal response': (
        '0.1 nA, 200 ms to the soma; [K]o kept in check by pump and buffer.',
        lambda P: dict(stimAmp=0.1, stimDur=200.0, T=30000.0),
        'Firing stops shortly after the pulse; Vm dips below EK; Vm, ENa, EK back to rest in ~17 s.'),
    'Fig 4: weakened pump (afterdischarge, clonic bursts)': (
        'As Fig 3 with the pump maximal rate cut by 44% (pumpScale 0.56, leaks unchanged).',
        lambda P: dict(stimAmp=0.1, stimDur=200.0, pumpScale=0.56, T=60000.0),
        'Firing outlasts the pulse by several hundred ms, then recurring bursts without further input.'),
    'Fig 5-7: SD-like depolarisation': (
        'gNa,P increased everywhere (x3: the paper does not give the factor) and NMDA (10e-5) in the '
        'dendrites; 0.2 nA, 500 ms.',
        lambda P: dict(stimAmp=0.2, stimDur=500.0, T=60000.0, **_sd(P)),
        'Afterdischarge, then Vm settles depolarised (-40 to -20 mV) for ~25 s, then repolarises with an '
        'undershoot. [K]o peaks near 30 mM, [Na]o falls to ~30 mM.'),
    'Fig 8: glial threshold lowered (no SD)': (
        'As Fig 5-7 with the buffer threshold lowered by 2 mM (Kth 15 -> 13; the paper: 10 -> 8 mM).',
        lambda P: dict(stimAmp=0.2, stimDur=500.0, T=60000.0, Kth=13.0, **_sd(P)),
        '[K]o stays below 7.9 mM; firing during the pulse only; no SD.'),
    'Fig 9: SD with INa,P only': (
        'No INa,T and no NMDA; gNa,P increased (x3) in soma and dendrites; 0.3 nA, 500 ms.',
        lambda P: dict(stimAmp=0.3, stimDur=500.0, T=60000.0, gNaT=np.array([0.0, 0.0]),
                       gNaP=np.asarray(P['gNaP']) * 3.0),
        'SD-like depolarisation in soma and dendrites.'),
    'Fig 10: SD with NMDA only (dendrites)': (
        'Soma: IK,DR and IK,A only. Dendrites: K currents + NMDA. 2 nA for 2 s.',
        lambda P: dict(stimAmp=2.0, stimDur=2000.0, T=30000.0, gNaT=np.array([0.0, 0.0]),
                       gNaP=np.array([0.0, 0.0]), gNMDA=np.array([0.0, 0.1])),
        'No active soma response; the dendrites generate an SD-like response and repolarise in < 8 s.'),
}


def apply_preset(P, name):
    P = dict(P)
    P.update(PRESETS[name][1](P))
    return P
