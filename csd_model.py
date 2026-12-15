"""
csd_model.py - model core for csd_gui.py (no GUI code, so it can also be run from
scripts and in worker processes).

  run_model(P, label, progress)   one simulation; P from default_params()
  run_job(i, label, P)            same, for a process pool (progress/cancel via pool_init)
  cell_setup(P, net)              per-neuron resting state, leaks and pump (also for checks)

The time loop (_kernel) is compiled with numba; the first call after a code change
compiles it (~20-40 s) and caches the result in __pycache__.

=====================================================================================
MODEL: single-compartment (point) neurons combining
  [P] Pospischil et al. 2008, Biol Cybern 99:427-441  - cell-type membrane models
  [K] Kager, Wadman & Somjen 2000, J Neurophysiol 84:495-512 - ion handling, CSD currents
Everything else is labelled [S] Campagnola 2022 supplement, [H] Human Protein Atlas
single-nucleus brain data (Siletti 2023; SCN5A share), [L] layer composition (Fang 2022,
Alonso-Nanclares 2008, Choi 2006), [N] Nicholson & Sykova
1998 (ECS diffusion), [A] project notes, [G] guess / modelling choice.

Membrane equation (one compartment, Cm = 1 uF/cm2 [P]):
  Cm dV/dt = -( INa,T + IKd + IM + IT + IL            Pospischil currents  [P]
              + INa,P + IK,A + INMDA                   Kager currents      [K]
              + INa,leak + IK,leak + Ifix + Ipump      Kager leaks + pump  [K]
              + Isyn + Iinput )                        network             [S][G]
  INa,T  Traub-Miles m3h with VT, gNa per type [P]; split into non-SCN5A / SCN5A WT /
         SCN5A variant pools (shifts, tau scaling, late current) [A].
  IKd    Traub-Miles n4 with VT [P].     IM   Yamada p, tau_max per type [P].
  IT     s_inf^2 u, Vx shift (LTS cells) [P].  IL  q2 r (IB cells; 0 by default) [P].
         Ca2+ is not tracked by either paper: ECa = 120 mV fixed [P].
  INa,P  Kager m2h, ultra-slow inactivation (p. 498) [K].
  IK,A   Kager m2h (p. 498) [K].
  INMDA  Kager [K]o-gated m h with Mg block 1 + 0.33 [Mg] exp(-(0.07 V + 0.7)), carries
         Na+ and K+ (p. 499) [K].
  Leaks  Na leak g(V - ENa), K leak g(V - EK), fixed leak g(V - Efix), Ohmic (p. 496) [K].
  Pump   Imax (1 + KmK/[K]o)^-2 (1 + KmNa/[Na]i)^-3; 3 Na out, 2 K in (p. 500) [K].
Ion bookkeeping [K]: [Na]i, [K]i per neuron; [Na]o, [K]o on a 2-D extracellular grid
  (interstitial volume = ISVF x cell volume, ISVF 0.15, p. 499), every Na+ and K+ current
  (channels, leaks, pump, AMPA/NMDA cation share, Poisson input) changes them.
  ENa, EK follow the concentrations (Nernst; optional GHK, see below).
Glial buffer [K]: K + B <-> KB on every grid point, Btot 500 mM, backward k1 0.0008/ms,
  forward k2 = 0.0008 / (1 + exp(([K]o - 15)/-1.09)) per mM per ms (p. 500).
Diffusion: [K]o and [Na]o diffuse on the grid with tortuosity-corrected coefficients [N]
  (Kager's single cell has no diffusion; this is the network's only addition to the
  ion handling). Edges open by default: the tissue border sees bath Ko0 / Nao0, so ions
  diffuse out (the 2 mm patch is surrounded by tissue at rest) [G]; k['openEdge'] = 0 gives
  no-flux edges, which made the corners, where few cells set [K]o, ignite spontaneously.

HOW THE TWO PAPERS ARE JOINED (choices, because the papers do not overlap):
  1. Spike currents: Kager's INa,T and IK,DR have the same role as Pospischil's INa and
     IKd; Pospischil's are used because they are fitted per cell type. Using both would
     count the spike currents twice.
  2. Kager-only currents (INa,P, IK,A, INMDA) use Kager's printed gmax taken as
     conductances in the same units as Pospischil's: gNaP 2e-5 S/cm2 = 0.02 mS/cm2,
     gKA 10e-5 = 0.1, gNMDA 0 (10e-5 = 0.1 in Kager's SD runs, which also raise gNaP by an
     unstated factor). Not used: scaling them by Kager's ratios to its own spike currents
     (gNaP = 0.02 gNa = 1.1 mS/cm2 for RS); that makes the LTS (SST) cell fire with no
     input and cuts the RS cell's distance to threshold ~20-fold, i.e. it overrides the
     Pospischil fits.
  3. Leak and pump: Pospischil fits one leak (gleak, Eleak) per cell type. Kager splits
     the leak into Na, K and fixed parts and says "the leak conductances and the pump
     maximal turnover rate were set to achieve a stable membrane potential" (p. 500).
     That is done here per cell: at the resting potential V0 of the Pospischil cell
     (with all active currents, resting concentrations)
       - Na flux is zero:  gNaL (V0 - ENa) + INa,active + 3 Ipump = 0
       - K flux is zero:   gKL (V0 - EK) + IK,active - 2 Ipump = 0
       - total leak conductance = Pospischil gleak, a fraction fixFrac of it fixed leak
       - net current is zero (Efix absorbs the Ca2+ current at rest)
     so the passive leak + pump reproduce Pospischil's leak current exactly at resting
     concentrations, and Imax follows. Kager's printed Na:K leak ratio, 2:7, is exactly
     what this flux balance gives at -70 mV, which supports the procedure. fixFrac (the
     fixed-leak share of gleak, per type) defaults to 0. Kager's printed share, 20/29 = 0.69,
     is solvable for every type (largest: E 0.975, PV 0.985, SST 0.905, VIP 0.89) and makes V
     follow [K]o ~3x less, but the pump is ~2.5x weaker and the invaded cells never recovered
     (tests/t11_gain). The Ca2+ (IT, IL) current at rest is balanced
     by a constant term (the fixed leak's limit gFix -> 0 at constant gFix * Efix),
     standing for Ca2+ extrusion, which neither paper models.
  4. Concentrations at rest are Kager's ([K]o 3.5, [K]i 133.5, [Na]o 140, [Na]i 10 mM,
     p. 500), so ENa = +70.5 and EK = -97.2 mV instead of Pospischil's fixed +50 / -90.
  5. Surface-to-volume ratio for ion bookkeeping: Kager's soma, Table 1, 1586 um2 /
     2160 um3 = 0.734 um-1, because a point neuron with Pospischil's (somatic) current
     density stands for the soma. Kager's whole cell (Table 1 totals, 3.64 um-1) is mostly
     thin dendrite and gave 5x the ECS gain cE = SVi / ISVF / F (mM/s of [K]o per uA/cm2:
     0.51 now, 2.5 with 3.64, 0.31 in the pre-Kager draft). (Pospischil's L = d cylinder only
     sets the membrane area used to convert nS and nA to per-area units.)
  6. Driving force: Pospischil's currents are Ohmic; Kager's active currents are GHK.
     Default 'nernst' keeps every channel current Ohmic with ENa, EK from the actual
     concentrations, so Pospischil's cell-type firing is unchanged at rest. ghk = 1 uses
     GHK for all Na+ and K+ channel currents (not the leaks, which Kager gives as Ohmic),
     each scaled so that it equals the Ohmic current near rest.
  7. Synaptic AMPA and Poisson input, and INMDA, are cation channels: their current is
     split between Na+ and K+ so that it reverses at 0 mV at rest (aNa = -EK/(ENa-EK)).
     GABA-A carries Cl- (not tracked), Egaba fixed. KCC2 (NOT from either paper [G]; K-Cl
     cotransport, electroneutral): the Cl- entering through GABA-A, gI (V - Egaba), is taken
     to leave with an equal K+ flux, which is added to the cell's K+ bookkeeping only (not to
     V). Without it, at steady state the GABA-A charge is carried by net K+ uptake (Na+ flux
     is zero after pump calibration), so inhibited cells drained [K+]o below Ko0 and every
     layer except the driven L4 settled below its starting Vm.
Removed from the previous (pre-Kager) network because neither paper has them: glial
  Michaelis-Menten uptake, bath K+ clearance, intracellular restoring term (homTau),
  subtraction of the resting release, the guessed Cl- leak and the guessed NaP kinetics.
NOT from either paper [G], ON by default because the paper-only model has no wave with
  recovery (see tests/README.md) - k['Vup'], k['Kmup'], k['tauRet'], k['tauBath']: delayed glial K+ handling on top of Kager's fast local buffer. A second,
  slow glial store Gl per grid point takes up excess [K+]o (saturating, Hill exponent
  k['upHill'], default 1 so that it damps small excursions at Vup/Kmup per s; 2 = the
  pre-Kager form, zero slope at rest) and releases it back to the ECS with time constant tauRet,
  so K+ is held during the wave and handed back afterwards, when the neurons' pumps take it
  in again (K+ is conserved). Na+ is not touched by the glia. Optional bath/vascular pull of
  [K+]o to Ko0 (tauBath). Glial K+ replenishment, k['Vrel'] (mM/s, default 0.5 = Vup; 0 = off):
  below Ko0 the glia release K+ at Vrel |dK| / (Kmup + |dK|) (Kir4.1 conducts both ways), from
  the large astrocyte K+ pool rather than the store Gl, so this term adds K+. It targets the
  post-wave [K+]o undershoot (~2 mM), which hyperpolarized all layers except L4. Kager's buffer stays as the fast local buffer, in Kager's form and
  rates, but with capacity Btot 5 mM instead of Kager's 500 [G]: with 500 no stimulus tested
  gives a spreading wave (the trigger's K+ is absorbed). Btot was 25 at SVi 3.64 and is scaled
  with the ECS gain (25 x 0.734 / 3.64), since what decides whether release can fill the
  buffer is Btot / cE. Defaults: Btot 5, Vup 0.5 mM/s, Kmup 10 mM, upHill 1, tauRet 30 s,
  tauBath 90 s, rampT 0 (the ramp is not needed once the pumps are calibrated, below).
Also NOT from either paper [G], ON by default:
  - Pump calibration under drive (pumpCal s per pass, pumpCalIter passes): the leak/pump
    balance above is for a silent cell, but the drive (L4 E: 1000 Hz x 1 nS x 2 ms ~ 0.017
    mS/cm2, about gleak) adds a large Na+ load. Before the run, with the full drive on and
    concentrations and grid held at rest, each neuron's mean Na+ influx is measured and its
    Imax is set so the pump carries it at resting [Na]i, [K]o (secant solve, since a bigger
    pump hyperpolarises and lets less Na+ in). The network starts at its driven steady state:
    no [Na]i drift, no start-up burst, firing flat (tests/t12_cal). pumpCal 0 = off.
  - INa,T slow inactivation (naSlow: V1/2 -55 mV, k 5 mV, tau 40 s; tau 0 = off), on every
    INa,T pool. The Traub-Miles INa,T of Pospischil's cells has a window current large
    enough (~3% of gNa at -30 mV) that each cell has a second stable state near -22 mV even
    at resting concentrations; after a wave the cells stayed there for good (tests/t12).
    Slow inactivation removes that state; with tau 2-5 s the wave does not spread, with
    tau 20-40 s it spreads and the tissue recovers (tests/t13-t15). Literature range for
    cortical Nav slow inactivation: V1/2 about -50 to -65 mV, onset over seconds to tens of
    seconds - to be checked against data.
Speed choices (Dec 14 2026): serial kernels (the GUI runs variants in parallel processes;
  per-step thread start-up for 100 neurons cost more than it saved), Kager buffer advanced in
  closed form once per dtK (was 10 Euler sub-steps), pump calibration 2 passes x 10 s and done
  once per GUI run on the wild type (calibrate_pumps, P['_ImaxCal']), dt 0.1 ms, T 180 s.
Front detection: tcross counts only crossings after the stimulus onset (stimT0), and the
  speed fit uses only crossings 4-connected to the trigger disc (spontaneous events elsewhere
  are ignored).
  Paper-only model: Btot 500, Vup = tauRet = tauBath = 0, rampT 0.
Stimulus k['stim'] = -1 is a control: nothing in the disc changes.
"""
import math
import numpy as np
from numba import njit

RTF = 26.7          # RT/F in mV at 37 C [K]
F = 96485.0         # C/mol
TYPES = ['E', 'PV', 'SST', 'VIP']
LAYERS = ['L1/2', 'L3', 'L4', 'L5', 'L6']
SV_KAGER = (1586.0 + 16408.0 + 10324.0) / (2160.0 + 3852.0 + 1762.0)   # um-1, Kager Table 1 totals
SV_SOMA = 1586.0 / 2160.0                                             # um-1, Kager Table 1 soma (point neuron)


class Cancelled(Exception):
    pass


def vtrap(x, y):
    z = x / y
    small = np.abs(z) < 1e-6
    return np.where(small, y * (1 - z / 2), x / np.expm1(np.where(small, 1.0, z)))


# =============================================================================
#  PARAMETERS
# =============================================================================
def default_params():
    """Per-type arrays are (E, PV, SST, VIP) = Pospischil (RS Fig 2a, FS Fig 4, LTS Fig 9,
    RS-inhibitory Fig 2b). Units: mS/cm2, uA/cm2, mV, ms, mM, um."""
    return dict(
        seed=1, L=2.0, thick=2.71,                                   # mm; thickness Demirci & Holland 2022 [A]
        # Layer composition (see notes file, "Layer composition"):
        #   layerFrac  relative thickness L1/2..L6: Choi 2006 hIP1 II-VI widths, L1 assumed 9% [L][G]
        #   layerN     thickness x neuron density (Alonso-Nanclares 2008, BA21), rounded to 100 [L]
        #   typeFrac   E:I 70:30 and PV 25 / SST 30 / VIP+LAMP5 45% of I overall (Fang 2022, MTG
        #              MERFISH); the per-layer split is fitted to those totals - APPROXIMATE [L][G]
        layerFrac=np.array([0.166, 0.414, 0.067, 0.174, 0.178]),
        layerN=np.array([22, 31, 15, 19, 13]),
        typeFrac=np.array([[0.60, 0.048, 0.072, 0.280],              # rows layers; cols E PV SST VIP(+LAMP5)
                           [0.70, 0.075, 0.084, 0.141],
                           [0.75, 0.095, 0.095, 0.060],
                           [0.72, 0.092, 0.118, 0.070],
                           [0.78, 0.066, 0.092, 0.062]]),
        dt=0.1, dtK=1.0, tSettle=0.3, T=180.0, recDt=10.0, snapDt=500.0, spkThr=-10.0,
        # ---- Pospischil 2008 cell types [P] ------------------------------------------
        Cm=1.0,
        cellD=np.array([61.4, 56.9, 89.2, 61.8]),                    # um, cylinder L = d
        gleak=np.array([0.0205, 0.038, 0.019, 0.0133]),
        Eleak=np.array([-70.3, -70.4, -50.0, -56.2]),
        gNa=np.array([56.0, 58.0, 50.0, 10.0]),
        VT=np.array([-56.2, -57.9, -50.0, -67.9]),
        gKd=np.array([6.0, 3.9, 4.0, 2.1]),
        gM=np.array([0.075, 0.0787, 0.028, 0.098]),
        tauMax=np.array([608.0, 502.0, 4000.0, 934.0]),              # LTS: Fig 9 gives none -> default 4 s
        gT=np.array([0.0, 0.0, 0.4, 0.0]),
        Vx=np.array([2.0, 2.0, -7.0, 2.0]),                          # default 2 mV, LTS -7
        gL=np.array([0.0, 0.0, 0.0, 0.0]),                           # IB cells only (none here)
        ECa=120.0,
        # ---- Kager 2000 currents, printed gmax as mS/cm2 (docstring 2) -------------------
        gNaP=np.array([0.02, 0.02, 0.02, 0.02]),                     # 2e-5 S/cm2 [K]
        gKA=np.array([0.1, 0.1, 0.1, 0.1]),                          # 10e-5 S/cm2 [K]
        gNMDA=np.array([0.0, 0.0, 0.0, 0.0]),                        # 10e-5 in [K] SD runs
        Mg=1.2,
        nmda=dict(tauAct=2.0, Kha=13.5, Ksa=1.42, tauDes=2000.0, Khi=6.75, Ksi=0.71),
        # ---- Kager leak / pump / ions -------------------------------------------------
        # share of gleak that is fixed leak, per type (docstring 3): Kager 20/29 = 0.69 [K]
        # (largest solvable shares: E 0.975, PV 0.985, SST 0.905, VIP 0.89)
        fixFrac=np.array([0.0, 0.0, 0.0, 0.0]),
        pumpCal=10.0, pumpCalIter=2,                                 # s per pass, passes (secant) to size each pump under drive [G]
        pumpScale=1.0,                                               # x Imax after balancing ([K] Fig 4: 0.56)
        KmK=3.5, KmNa=10.0,
        Ko0=3.5, Ki0=133.5, Nao0=140.0, Nai0=10.0,
        ISVF=0.15, SVi=SV_SOMA,                                      # ECS / cell volume; um-1 (soma: point neuron;
                                                                     # whole cell SV_KAGER = 3.64 gave 5x the ECS gain)
        ghk=0,                                                       # 0 Nernst (Ohmic), 1 GHK driving force
        # ---- SCN5A-type pool inside INa,T [A, G] ----------------------------------------
        # SCN5A / (SCN1A+2A+3A+8A) per type, Human Protein Atlas single-nucleus cerebral cortex
        # (Siletti 2023), cell-weighted class means: excitatory 0.15%, MGE (PV, SST) 0.32%,
        # CGE (VIP) 0.94% [H]; see data/ and the notes file. Previous stand-ins 2/2/3/8%.
        scn5aFrac=np.array([0.0015, 0.0032, 0.0032, 0.0094]),
        scn5aLayerW=np.array([1.0, 1.0, 1.0, 1.0, 1.0]), scn5aScale=1.0,   # no layer data: flat
        nav15_dVact=0., nav15_dVinact=0.,
        mut=dict(peakScale=1., dVact=0., dVinact=0., tauInactScale=1., lateFrac=0., recScale=1.),
        mutFrac=0.0,
        # ---- INa,T slow inactivation (all pools) [G]: s_inf = 1/(1+exp((V-V12)/k)), tau constant (ms;
        # 0 = off). Not in Pospischil or Kager; removes the Traub-Miles window-current state near
        # -22 mV (depolarisation block that never ends). Literature range for cortical Nav slow
        # inactivation: V1/2 about -50 to -65 mV, onset over seconds - to be checked against data.
        naSlow=dict(V12=-55.0, k=5.0, tau=40000.0),                 # tau 40 s: tests/t14-t15
        # ---- synapses [S] -----------------------------------------------------------------
        Eampa=0., Egaba=-75.,
        kcc2=1,                # 1: GABA-A Cl- leaves via KCC2 with an equal K+ flux (ions only) [G]; 0: off
        synTauE=2., synTauI=6., bgRate=400., bgW=0.004,
        wEE=0.0039, wEI=0.0095, wIE=0.0067, wII=0.0060,              # mS/cm2 from human 90th-pct PSPs [S]
        Udep=np.array([0.08, 0.2]), tauRec=500.0,                    # short-term depression, E / I presyn [S]
        # ---- extracellular grid -------------------------------------------------------------
        k=dict(NG=64, sigma=0.2,                                     # grid points per side; release kernel (mm) [G]
               D=7.7e-7, DNa=5.2e-7,                                 # mm2/ms: free D / tortuosity 1.6^2 [N]
               Btot=5.0, kb1=0.0008, kb2=0.0008, Kth=15.0, Kslope=1.09,     # fast local buffer, Kager form [K];
                                                                     # Btot: Kager 500; 25 [G] at SVi 3.64, scaled
                                                                     # with the ECS gain to 25 x SV_SOMA/SV_KAGER = 5
               bolus=40., trigX=0.2, trigY=0.2, trigR=0.5, thr=15.,       # K+ trigger, front threshold [G]
               # stimulus in the trigger disc: -1 none (control: nothing in the disc changes); 0 K+ bolus (one-off, to 'bolus' mM); 1 KCl application
               # ([K+]o held >= 'bolus' mM for stimDur); 2 current injection ('stimI' nA into every
               # neuron in the disc for stimDur, as Kager's somatic stimulus); 3 pump block (Imax = 0
               # in disc neurons for stimDur, ouabain-like). Times in s from the end of settling.
               stim=1, stimI=0.5, stimDur=10.0, stimT0=30.0,              # stimT0: onset (s after settling)
               # ---- NOT from Kager or Pospischil: optional K+ clearance [G]. All OFF at 0.
               # Delayed glial store Gl (mM, per litre of ECS) at every grid point:
               #   uptake  ECS -> Gl:  Vup (Ko-Ko0)^2 / (Kmup^2 + (Ko-Ko0)^2)   mM/s
               #   return  Gl -> ECS:  Gl / tauRet                               (s; 0 = never returned)
               # K+ is conserved (Na+ not touched); the cells take the returned K+ back in with their
               # own pumps. tauBath: linear pull of [K+]o to Ko0 (s), vascular / bath exchange.
               # Working values (tests/t7_rec, t8_verify): 5 mM/s, 10 mM, 30 s, 45 s. Set all four to 0
               # (and Btot 500, rampT 0) for the paper-only model.
               Vup=0.5, Kmup=10.0, tauRet=30.0, tauBath=90.0,
               upHill=1.0,             # uptake Hill exponent: 1 damps small excursions (slope Vup/Kmup at rest),
                                       # 2 (previous) has zero slope at rest
               openEdge=1,                     # 1: grid edges open to bath (Ko0, Nao0) [G]; 0: no-flux
               Vrel=0.5),              # mM/s: max glial K+ release when [K+]o < Ko0 (Kmup, upHill shape) [G]; 0 = off
        rampT=0.0,             # s: background and Poisson rates ramp linearly from 0 over rampT [G]
        targetInDeg=10.0, connScale=4.0, sigmaC=0.13, sigmaS=0.26, wS=0.2,
        # ---- external Poisson drive (nS events, optional DC in nA), per target cell [G] ----
        inp=dict(rate=1000., w=1.0, tau=2.0, dc=0.0, start=0.0, stop=1e4),
        inLayerW=np.array([0., 0., 1., 0., 0.]),
        inTypeW=np.array([1., 0., 0., 0.]),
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
    layer = np.array([[1.4, 0.15, 0.1, 0.1, 0.1],              # [G] placeholder, not from a source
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


# =============================================================================
#  CHANNEL KINETICS (numba; V in mV, rates in 1/ms)
# =============================================================================
@njit(cache=True, inline='always')
def _vt(x, y):
    """x / (exp(x / y) - 1) with the removable singularity at x = 0."""
    z = x / y
    if abs(z) < 1e-6:
        return y * (1.0 - z / 2.0)
    return x / math.expm1(z)


@njit(cache=True, inline='always')
def _ghk(V, ci, co):
    z = V / RTF
    if abs(z) < 1e-6:
        return RTF * (ci - co) * (1.0 + z / 2.0)
    e = math.exp(-z)
    return V * (ci - co * e) / (1.0 - e)


# Pospischil [P]
@njit(cache=True, inline='always')
def na_rates(Vm, Vh):          # Vm = V - VT - dVact, Vh = V - VT - dVinact
    am = 0.32 * _vt(-(Vm - 13.0), 4.0)
    bm = 0.28 * _vt(Vm - 40.0, 5.0)
    ah = 0.128 * math.exp(-(Vh - 17.0) / 18.0)
    bh = 4.0 / (1.0 + math.exp(-(Vh - 40.0) / 5.0))
    return am, bm, ah, bh


@njit(cache=True, inline='always')
def kd_rates(Vn):              # Vn = V - VT
    return 0.032 * _vt(-(Vn - 15.0), 5.0), 0.5 * math.exp(-(Vn - 10.0) / 40.0)


@njit(cache=True, inline='always')
def m_inf_tau(V, tauMax):
    return (1.0 / (1.0 + math.exp(-(V + 35.0) / 10.0)),
            tauMax / (3.3 * math.exp((V + 35.0) / 20.0) + math.exp(-(V + 35.0) / 20.0)))


@njit(cache=True, inline='always')
def t_gates(V, Vx):            # s_inf, u_inf, tau_u
    s = 1.0 / (1.0 + math.exp(-(V + Vx + 57.0) / 6.2))
    u = 1.0 / (1.0 + math.exp((V + Vx + 81.0) / 4.0))
    tu = (30.8 + (211.4 + math.exp((V + Vx + 113.2) / 5.0)) / (1.0 + math.exp((V + Vx + 84.0) / 3.2))) / 3.7
    return s, u, tu


@njit(cache=True, inline='always')
def l_rates(V):                # aq, bq, ar, br
    return (0.055 * _vt(-27.0 - V, 3.8), 0.94 * math.exp((-75.0 - V) / 17.0),
            0.000457 * math.exp((-13.0 - V) / 50.0), 0.0065 / (math.exp((-15.0 - V) / 28.0) + 1.0))


# Kager [K] (p. 498-499, as printed)
@njit(cache=True, inline='always')
def nap_rates(V):              # m_inf, tau_m, ah, bh
    return (1.0 / (1.0 + math.exp(-(0.143 * V + 5.67))), 6.0,
            5.12e-8 * math.exp(-(0.056 * V + 2.94)), 1.6e-6 / (1.0 + math.exp(-(0.2 * V + 8.0))))


@njit(cache=True, inline='always')
def ka_rates(V):
    return (0.02 * _vt(-V - 56.9, 10.0), 0.0175 * _vt(V + 29.9, 10.0),
            0.016 * math.exp(-(0.056 * V + 4.61)), 0.5 / (1.0 + math.exp(-(0.2 * V + 11.98))))


# column indices of the per-neuron parameter matrix CP and gate matrix GT
CP_NAMES = ['VT', 'gKd', 'gM', 'tauMax', 'gT', 'Vx', 'gL', 'gNaP', 'gKA', 'gNMDA',
            'gNaL', 'gKL', 'gFix', 'FixGE', 'Imax', 'Udep', 'wIn', 'Idc', 'lamIn', 'cNa', 'cK',
            'Istim', 'pumpStim']
GT_NAMES = ['n', 'p', 'u', 'q', 'r', 'napm', 'naph', 'kam', 'kah', 'nmdam', 'nmdah', 'sNa']


# =============================================================================
#  RESTING STATE, LEAKS AND PUMP (numpy, once per run)
# =============================================================================
def _s_inf(V, C):
    """Steady state of the INa,T slow inactivation gate (1 when switched off)."""
    if C.get('sTau', 0) <= 0:
        return 1.0
    return 1 / (1 + np.exp((V - C['sV12']) / C['sK']))


def _ss_currents(V, C, Ko, Ki, Nao, Nai, Kha, Ksa, Khi, Ksi, Mg, aNa):
    """Steady-state active currents (uA/cm2, outward +), Ohmic with Nernst potentials.
    V has shape (N,) or (N, M) (per-neuron rows). Returns INa, IK, ICa."""
    ENa = RTF * np.log(Nao / Nai); EK = RTF * np.log(Ko / Ki)
    col = (lambda a: a[:, None]) if np.ndim(V) > 1 else (lambda a: a)
    VT = col(C['VT'])
    gna = 0.0
    for c in range(3):
        Vm = V - VT - col(C['dVa'][:, c]); Vh = V - VT - col(C['dVi'][:, c])
        am = 0.32 * vtrap(-(Vm - 13), 4); bm = 0.28 * vtrap(Vm - 40, 5)
        ah = 0.128 * np.exp(-(Vh - 17) / 18); bh = 4 / (1 + np.exp(-(Vh - 40) / 5))
        hh = ah / (ah + bh); lf = col(C['late'][:, c])
        gna = gna + col(C['GNa'][:, c]) * (am / (am + bm)) ** 3 * (hh + lf * (1 - hh))
    gna = gna * _s_inf(V, C)                                          # INa,T slow inactivation
    Vn = V - VT
    an = 0.032 * vtrap(-(Vn - 15), 5); bn = 0.5 * np.exp(-(Vn - 10) / 40)
    gk = col(C['gKd']) * (an / (an + bn)) ** 4 + col(C['gM']) / (1 + np.exp(-(V + 35) / 10))
    Vx = col(C['Vx'])
    s = 1 / (1 + np.exp(-(V + Vx + 57) / 6.2)); u = 1 / (1 + np.exp((V + Vx + 81) / 4))
    aq = 0.055 * vtrap(-27 - V, 3.8); bq = 0.94 * np.exp((-75 - V) / 17)
    ar = 0.000457 * np.exp((-13 - V) / 50); br = 0.0065 / (np.exp((-15 - V) / 28) + 1)
    gca = col(C['gT']) * s ** 2 * u + col(C['gL']) * (aq / (aq + bq)) ** 2 * (ar / (ar + br))
    mp = 1 / (1 + np.exp(-(0.143 * V + 5.67)))
    ah = 5.12e-8 * np.exp(-(0.056 * V + 2.94)); bh = 1.6e-6 / (1 + np.exp(-(0.2 * V + 8)))
    gna = gna + col(C['gNaP']) * mp ** 2 * ah / (ah + bh)
    am = 0.02 * vtrap(-V - 56.9, 10); bm = 0.0175 * vtrap(V + 29.9, 10)
    ah = 0.016 * np.exp(-(0.056 * V + 4.61)); bh = 0.5 / (1 + np.exp(-(0.2 * V + 11.98)))
    gk = gk + col(C['gKA']) * (am / (am + bm)) ** 2 * ah / (ah + bh)
    gn = col(C['gNMDA']) / (1 + math.exp((Kha - Ko) / Ksa)) / (1 + math.exp((Ko - Khi) / Ksi)) \
        / (1 + 0.33 * Mg * np.exp(-(0.07 * V + 0.7)))
    return (gna + aNa * gn) * (V - ENa), (gk + (1 - aNa) * gn) * (V - EK), gca * (V - C['ECa'])


def cell_setup(P, net):
    """Per-neuron parameters, resting potential, Kager leak split and pump (docstring 3)."""
    N = net['N']; ty = net['type']; ly = net['layer']
    Ko, Ki, Nao, Nai = P['Ko0'], P['Ki0'], P['Nao0'], P['Nai0']
    ENa = RTF * math.log(Nao / Nai); EK = RTF * math.log(Ko / Ki)
    aNa = (P['Eampa'] - EK) / (ENa - EK)                               # cation channel Na share (docstring 7)
    f = np.minimum(1, P['scn5aFrac'][ty] * P['scn5aLayerW'][ly] * P['scn5aScale'])
    mf = P['mutFrac']; mu = P['mut']; gNa = P['gNa'][ty]
    C = dict(VT=P['VT'][ty].astype(float), gKd=P['gKd'][ty].astype(float), gM=P['gM'][ty].astype(float),
             tauMax=P['tauMax'][ty].astype(float), gT=P['gT'][ty].astype(float), Vx=P['Vx'][ty].astype(float),
             gL=P['gL'][ty].astype(float), ECa=float(P['ECa']),
             gNaP=P['gNaP'][ty].astype(float), gKA=P['gKA'][ty].astype(float), gNMDA=P['gNMDA'][ty].astype(float),
             sV12=float(P['naSlow']['V12']), sK=float(P['naSlow']['k']), sTau=float(P['naSlow']['tau']))
    C['GNa'] = np.stack([(1 - f) * gNa, f * (1 - mf) * gNa, f * mf * gNa * mu['peakScale']], 1)
    C['dVa'] = np.zeros((N, 3)); C['dVi'] = np.zeros((N, 3))
    C['dVa'][:, 1:] = P['nav15_dVact']; C['dVi'][:, 1:] = P['nav15_dVinact']
    C['dVa'][:, 2] += mu['dVact']; C['dVi'][:, 2] += mu['dVinact']
    C['tauI'] = np.ones((N, 3)); C['tauI'][:, 2] = mu['tauInactScale']
    C['recS'] = np.ones((N, 3)); C['recS'][:, 2] = mu['recScale']
    C['late'] = np.zeros((N, 3)); C['late'][:, 2] = mu['lateFrac']
    nm = P['nmda']; args = (Ko, Ki, Nao, Nai, nm['Kha'], nm['Ksa'], nm['Khi'], nm['Ksi'], P['Mg'], aNa)
    gleak = P['gleak'][ty].astype(float); Eleak = P['Eleak'][ty].astype(float)
    # resting potential of the Pospischil cell with all active currents: first upward zero crossing
    Vg = np.arange(-110.0, -20.0, 0.02)
    INa, IK, ICa = _ss_currents(np.broadcast_to(Vg, (N, Vg.size)), C, *args)
    fV = gleak[:, None] * (Vg - Eleak[:, None]) + INa + IK + ICa
    V0 = np.full(N, np.nan)
    for i in range(N):
        j = np.where((fV[i, :-1] <= 0) & (fV[i, 1:] > 0))[0]
        if j.size:
            j = j[0]; V0[i] = Vg[j] - fV[i, j] * (Vg[j + 1] - Vg[j]) / (fV[i, j + 1] - fV[i, j])
    if np.isnan(V0).any():
        bad = sorted({TYPES[t] for t in ty[np.isnan(V0)]})
        raise ValueError(f'No stable resting potential between -110 and -20 mV for {bad} cells.')
    INa, IK, ICa = _ss_currents(V0, C, *args)
    # Kager leak / pump balance
    a = ENa - V0; b = V0 - EK
    phi = np.broadcast_to(np.asarray(P['fixFrac'], float), (4,))[ty]    # per type (scalar also accepted)
    Ip = ((1 - phi) * gleak - INa / a + IK / b) / (3 / a + 2 / b)        # pump current at rest
    gNaL = (3 * Ip + INa) / a
    gKL = (2 * Ip - IK) / b
    gFix = phi * gleak
    if ((Ip < 0).any() or (gNaL < 0).any() or (gKL < 0).any()) and not P.get('_noLeakCheck', False):
        raise ValueError('Leak/pump balance has no non-negative solution (active Na/K currents at rest exceed '
                         'what the leak allows): lower fixFrac, gNaP, gKA or gM.')
    # fixed leak I = gFix (V - V0) - ICa(V0): zero net current at V0; with gFix > 0 this is
    # gFix (V - Efix), Efix = V0 + ICa(V0) / gFix. In the kernel it enters as gFix and the
    # constant FixGE = gFix V0 + ICa(V0) (the "g E" term).
    FixGE = gFix * V0 + ICa
    with np.errstate(divide='ignore', invalid='ignore'):
        EFix = np.where(gFix > 0, FixGE / np.where(gFix > 0, gFix, 1), np.nan)
    A0 = (1 + P['KmK'] / Ko) ** -2 * (1 + P['KmNa'] / Nai) ** -3
    Imax = Ip / A0
    # GHK scale so that the GHK current equals the Ohmic one at V0 and resting concentrations
    gh = lambda V, ci, co: V * (ci - co * np.exp(-V / RTF)) / (1 - np.exp(-V / RTF))
    cNa = (V0 - ENa) / gh(V0, Nai, Nao); cK = (V0 - EK) / gh(V0, Ki, Ko)
    C.update(V0=V0, gleak=gleak, Eleak=Eleak, gNaL=gNaL, gKL=gKL, gFix=gFix, EFix=EFix, FixGE=FixGE, ICa0=ICa, Imax=Imax,
             Ipump0=Ip, cNa=cNa, cK=cK, aNa=aNa, ENa0=ENa, EK0=EK)
    return C


def rest_gates(C, V0, Ko):
    """Gates at their steady state at V0 (GT_NAMES order) and INa,T pool m, h."""
    N = V0.size
    m = np.zeros((N, 3)); h = np.zeros((N, 3))
    for c in range(3):
        Vm = V0 - C['VT'] - C['dVa'][:, c]; Vh = V0 - C['VT'] - C['dVi'][:, c]
        am = 0.32 * vtrap(-(Vm - 13), 4); bm = 0.28 * vtrap(Vm - 40, 5)
        ah = 0.128 * np.exp(-(Vh - 17) / 18); bh = 4 / (1 + np.exp(-(Vh - 40) / 5))
        m[:, c] = am / (am + bm); h[:, c] = ah / (ah + bh)
    Vn = V0 - C['VT']; an = 0.032 * vtrap(-(Vn - 15), 5); bn = 0.5 * np.exp(-(Vn - 10) / 40)
    G = np.zeros((N, len(GT_NAMES)))
    G[:, 0] = an / (an + bn)
    G[:, 1] = 1 / (1 + np.exp(-(V0 + 35) / 10))
    G[:, 2] = 1 / (1 + np.exp((V0 + C['Vx'] + 81) / 4))
    aq = 0.055 * vtrap(-27 - V0, 3.8); bq = 0.94 * np.exp((-75 - V0) / 17)
    ar = 0.000457 * np.exp((-13 - V0) / 50); br = 0.0065 / (np.exp((-15 - V0) / 28) + 1)
    G[:, 3] = aq / (aq + bq); G[:, 4] = ar / (ar + br)
    G[:, 5] = 1 / (1 + np.exp(-(0.143 * V0 + 5.67)))
    ah = 5.12e-8 * np.exp(-(0.056 * V0 + 2.94)); bh = 1.6e-6 / (1 + np.exp(-(0.2 * V0 + 8)))
    G[:, 6] = ah / (ah + bh)
    am = 0.02 * vtrap(-V0 - 56.9, 10); bm = 0.0175 * vtrap(V0 + 29.9, 10)
    ah = 0.016 * np.exp(-(0.056 * V0 + 4.61)); bh = 0.5 / (1 + np.exp(-(0.2 * V0 + 11.98)))
    G[:, 7] = am / (am + bm); G[:, 8] = ah / (ah + bh)
    G[:, 11] = _s_inf(V0, C)
    return m, h, G


# =============================================================================
#  TIME LOOP (numba)
# =============================================================================
@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _grid(K, Na, KB, Gl, Kn, Nn, tcross, rK, rNa, Wi, Wv, Wc, trig, t_s,
          dtK, DK, DNa, dx, K0, Vup, Kmup, rRet, rBath, kb1, kb2, Kth, Ksl, Btot, nBuf, dtb, thr, bolus, hold,
          openEdge, Na0, upH, cross, Vrel):
    """One extracellular step (every dtK): release from neurons (sparse weights Wi/Wv, Wc per grid
    point), diffusion, optional delayed glia / bath, Kager buffer, KCl hold. Serial: the variants
    run in parallel processes instead (thread start-up per step cost more than it saved);
    each grid point's arithmetic is the same as in the serial version."""
    NG = K.shape[0]
    for a in range(NG):
        for b in range(NG):
            g = a * NG + b
            sK = 0.0; sNa = 0.0
            for q in range(Wc[g]):
                i = Wi[g, q]; w = Wv[g, q]
                sK += w * rK[i]; sNa += w * rNa[i]
            kc = K[a, b]; nc = Na[a, b]
            # edges: open (outside held at bath Ko0 / Nao0, ions diffuse out) or no-flux
            ke = K0 if openEdge else kc
            ne = Na0 if openEdge else nc
            ku = K[a - 1, b] if a > 0 else ke; kd = K[a + 1, b] if a < NG - 1 else ke
            kl = K[a, b - 1] if b > 0 else ke; kr = K[a, b + 1] if b < NG - 1 else ke
            nu = Na[a - 1, b] if a > 0 else ne; nd = Na[a + 1, b] if a < NG - 1 else ne
            nl = Na[a, b - 1] if b > 0 else ne; nr = Na[a, b + 1] if b < NG - 1 else ne
            # non-paper clearance [G], 0 = off (see k['Vup'], k['tauRet'],
            # k['tauBath']): glial uptake into the store Gl, delayed return from Gl, bath
            ex = kc - K0
            ax = ex if ex > 0.0 else -ex
            if upH == 1.0:
                fs = ax / (Kmup + ax)
            else:
                exh = ax ** upH
                fs = exh / (Kmup ** upH + exh)
            up = Vup * fs if ex > 0.0 else 0.0
            # glial K+ replenishment [G] (Vrel = k['Vrel'], mM/s max; 0 = off): below Ko0 the glia
            # release K+ with the same saturation as the uptake (Kmup, upHill; Kir4.1 passes K+ both
            # ways), from the large astrocyte K+ pool (linked to the vasculature), not from the
            # store Gl, so it is a K+ source
            rel = Vrel * fs if ex < 0.0 else 0.0
            ret = rRet * Gl[a, b]
            Gl[a, b] += dtK * (up - ret)
            clr = up - ret - rel + rBath * (kc - K0)
            Kn[a, b] = kc + dtK * (DK * (ku + kd + kl + kr - 4.0 * kc) / (dx * dx) + sK - clr)
            Nn[a, b] = nc + dtK * (DNa * (nu + nd + nl + nr - 4.0 * nc) / (dx * dx) + sNa)
    for a in range(NG):
        for b in range(NG):
            kv = Kn[a, b]; kb = KB[a, b]
            # Kager glial buffer over dtK, closed form: with the forward rate k2 frozen at the
            # step's [K]o, the bound amount x obeys dx/dt = k2 (K - x)(Btot - KB - x) - kb1 (KB + x),
            # a Riccati equation a x^2 + b x + c with x(0) = 0, solved exactly:
            #   x(t) = 2c (1 - e^-Dt) / ((D - b) + (D + b) e^-Dt),  D = sqrt(b^2 - 4ac)
            k2 = kb2 / (1.0 + math.exp((kv - Kth) / (-Ksl)))
            fr = Btot - kb
            qb = -k2 * (kv + fr) - kb1
            qc = k2 * kv * fr - kb1 * kb
            D = math.sqrt(qb * qb - 4.0 * k2 * qc)
            e = math.exp(-D * dtK)
            x = 2.0 * qc * (1.0 - e) / ((D - qb) + (D + qb) * e)
            kv -= x; kb += x
            if kv < 0.05:
                kv = 0.05
            if hold and trig[a, b] and kv < bolus:
                kv = bolus                              # KCl application / delayed bolus
            K[a, b] = kv; KB[a, b] = kb
            nv = Nn[a, b]
            Na[a, b] = nv if nv > 0.5 else 0.5
            if cross and np.isnan(tcross[a, b]) and kv > thr:      # only after stimulus onset
                tcross[a, b] = t_s


@njit(cache=True, nogil=True)   # nogil: GUI stays responsive. Serial; variants run in parallel processes
def _kernel(it0, it1, I, S, CP, GNa, dVa, dVi, tauInact, recS,
            V, Nai, Ki, Ko_i, Nao_i, m, h, GT, gE, gI, gIn, xres, RaK, RaNa,
            K, Na, KB, Gl, tcross, Vrec, Korec, Naorec, Nairec, Kirec, spkc, Ksnap, Nasnap, Gsnap, tSnap,
            WE, WI, Wi, Wv, Wc, ix, iy, trig):
    """Advance the model from step it0+1 to it1 (inclusive); state arrays change in place."""
    nSet, nSim, nK, recN, nRec, snapN, nSnap, NG, nInOn, nInOff, nBuf, nStim, stimType, nT0 = (
        I[0], I[1], I[2], I[3], I[4], I[5], I[6], I[7], I[8], I[9], I[10], I[11], I[12], I[13])
    (dt, Cm, ECa, Egaba, aNa, spkThr, lateF, dE, dI, dIn, tauRec, pbg, bgW, dtK, DK, DNa, dx,
     KmK, KmNa, Btot, kb1, kb2, Kth, Ksl, thr, bolus, cI, cE, Mg, tAct, Kha, Ksa, tDes, Khi, Ksi,
     ghk, Vup, Kmup, rBath, K0, rRet, nRamp, openE, Na0, upH, frz, sV12, sK, sTau, kcc, Vrel) = (S[0], S[1], S[2], S[3], S[4], S[5], S[6], S[7], S[8], S[9], S[10], S[11],
             S[12], S[13], S[14], S[15], S[16], S[17], S[18], S[19], S[20], S[21], S[22], S[23], S[24], S[25],
             S[26], S[27], S[28], S[29], S[30], S[31], S[32], S[33], S[34], S[35], S[36], S[37], S[38], S[39], S[40], S[41], S[42], S[43],
             S[44], S[45], S[46], S[47], S[48], S[49], S[50])
    N = V.shape[0]
    NC = GNa.shape[1]
    spk = np.zeros(N, np.bool_)
    rK = np.empty(N); rNa = np.empty(N)
    Kn = np.empty((NG, NG)); Nn = np.empty((NG, NG))
    dtb = dtK / nBuf
    useGHK = ghk > 0.5
    openEdge = openE > 0.5
    frozen = frz > 0.5
    for it in range(it0 + 1, it1 + 1):
        is_ = it - nSet
        settle = is_ <= 0
        inOn = (nInOn < is_) and (is_ <= nInOff)
        stimOn = (nT0 < is_) and (is_ <= nT0 + nStim)
        for i in range(N):
            v = V[i]
            ko = Ko_i[i]; nao = Nao_i[i]; nai = Nai[i]; ki = Ki[i]
            ENa = RTF * math.log(nao / nai)
            EK = RTF * math.log(ko / ki)
            VT = CP[i, 0]
            # --- Pospischil INa,T pools (with SCN5A variant pool) ---
            gna = 0.0
            for c in range(NC):
                if GNa[i, c] == 0.0:
                    continue
                am, bm, ah, bh = na_rates(v - dVa[i, c] - VT, v - dVi[i, c] - VT)
                tm = 1.0 / (am + bm); minf = am * tm
                th = 1.0 / (ah + bh); hinf = ah * th
                if h[i, c] < hinf:
                    th = th / recS[i, c]
                else:
                    th = th * tauInact[i, c]
                m[i, c] = minf + (m[i, c] - minf) * math.exp(-dt / tm)
                h[i, c] = hinf + (h[i, c] - hinf) * math.exp(-dt / th)
                he = h[i, c]
                if c == 2:
                    he = he + lateF * (1.0 - he)
                gna += GNa[i, c] * m[i, c] ** 3 * he
            if sTau > 0.0:                                           # INa,T slow inactivation [G]
                sinf = 1.0 / (1.0 + math.exp((v - sV12) / sK))
                GT[i, 11] = sinf + (GT[i, 11] - sinf) * math.exp(-dt / sTau)
                gna *= GT[i, 11]
            # --- Pospischil IKd, IM ---
            an, bn = kd_rates(v - VT)
            ninf = an / (an + bn)
            GT[i, 0] = ninf + (GT[i, 0] - ninf) * math.exp(-dt * (an + bn))
            pinf, tp = m_inf_tau(v, CP[i, 3])
            GT[i, 1] = pinf + (GT[i, 1] - pinf) * math.exp(-dt / tp)
            gk = CP[i, 1] * GT[i, 0] ** 4 + CP[i, 2] * GT[i, 1]
            # --- Pospischil IT, IL (Ca2+, fixed ECa) ---
            gca = 0.0
            if CP[i, 4] > 0.0:
                sinf, uinf, tu = t_gates(v, CP[i, 5])
                GT[i, 2] = uinf + (GT[i, 2] - uinf) * math.exp(-dt / tu)
                gca += CP[i, 4] * sinf * sinf * GT[i, 2]
            if CP[i, 6] > 0.0:
                aq, bq, ar, br = l_rates(v)
                GT[i, 3] = aq / (aq + bq) + (GT[i, 3] - aq / (aq + bq)) * math.exp(-dt * (aq + bq))
                GT[i, 4] = ar / (ar + br) + (GT[i, 4] - ar / (ar + br)) * math.exp(-dt * (ar + br))
                gca += CP[i, 6] * GT[i, 3] ** 2 * GT[i, 4]
            # --- Kager INa,P, IK,A, INMDA ---
            if CP[i, 7] > 0.0:
                mi, tmp, ah, bh = nap_rates(v)
                GT[i, 5] = mi + (GT[i, 5] - mi) * math.exp(-dt / tmp)
                th = 1.0 / (ah + bh)
                GT[i, 6] = ah * th + (GT[i, 6] - ah * th) * math.exp(-dt / th)
                gna += CP[i, 7] * GT[i, 5] ** 2 * GT[i, 6]
            if CP[i, 8] > 0.0:
                am, bm, ah, bh = ka_rates(v)
                GT[i, 7] = am / (am + bm) + (GT[i, 7] - am / (am + bm)) * math.exp(-dt * (am + bm))
                GT[i, 8] = ah / (ah + bh) + (GT[i, 8] - ah / (ah + bh)) * math.exp(-dt * (ah + bh))
                gk += CP[i, 8] * GT[i, 7] ** 2 * GT[i, 8]
            gcat = gE[i] + gIn[i]                                   # cation channels (AMPA, input)
            if CP[i, 9] > 0.0:
                mi = 1.0 / (1.0 + math.exp((Kha - ko) / Ksa))
                hi = 1.0 / (1.0 + math.exp((ko - Khi) / Ksi))
                GT[i, 9] = mi + (GT[i, 9] - mi) * math.exp(-dt / tAct)
                GT[i, 10] = hi + (GT[i, 10] - hi) * math.exp(-dt / tDes)
                gcat += CP[i, 9] * GT[i, 9] * GT[i, 10] / (1.0 + 0.33 * Mg * math.exp(-(0.07 * v + 0.7)))
            gna += aNa * gcat
            gk += (1.0 - aNa) * gcat
            if useGHK:                                               # GHK chord factors
                dNa = v - ENa; dK = v - EK
                if abs(dNa) > 1e-6:
                    gna *= CP[i, 19] * _ghk(v, nai, nao) / dNa
                if abs(dK) > 1e-6:
                    gk *= CP[i, 20] * _ghk(v, ki, ko) / dK
            GNa_ = gna + CP[i, 10]                                   # + Na leak
            GK_ = gk + CP[i, 11]                                     # + K leak
            gtot = GNa_ + GK_ + gca + CP[i, 12] + gI[i]
            Esum = GNa_ * ENa + GK_ * EK + gca * ECa + CP[i, 13] + gI[i] * Egaba
            if inOn:
                Esum += CP[i, 17]
            Ip = CP[i, 14] / ((1.0 + KmK / ko) ** 2 * (1.0 + KmNa / nai) ** 3)
            if stimOn:
                Esum += CP[i, 21]                                    # injected current (type 2)
                Ip *= CP[i, 22]                                      # pump block (type 3)
            vnew = (v + dt / Cm * (Esum - Ip)) / (1.0 + dt / Cm * gtot)       # semi-implicit
            if not settle:
                INa = GNa_ * (vnew - ENa) + 3.0 * Ip
                IK = GK_ * (vnew - EK) - 2.0 * Ip
                # KCC2 [G, lit.]: the Cl- that GABA-A lets in is extruded 1:1 with K+ (electroneutral,
                # so V is untouched). Without it the GABA charge is carried by net K+ uptake at
                # steady state and the cells drain [K+]o below Ko0.
                IK += kcc * gI[i] * (vnew - Egaba)          # kcc = P['kcc2'] (1 on, 0 off)
                if frozen:                                           # pump calibration: fluxes only
                    RaK[i] += IK; RaNa[i] += INa
                    V[i] = vnew
                    spk[i] = (v < spkThr) and (vnew >= spkThr)
                    continue
                Nai[i] = nai - dt * INa * cI
                Ki[i] = ki - dt * IK * cI
                if Nai[i] < 0.1:
                    Nai[i] = 0.1
                if Ki[i] < 0.1:
                    Ki[i] = 0.1
                RaK[i] += IK * cE
                RaNa[i] += INa * cE
            s_ = (v < spkThr) and (vnew >= spkThr)
            spk[i] = s_
            V[i] = vnew
        anyspk = False
        for i in range(N):
            if spk[i]:
                anyspk = True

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
                    xres[j] *= (1.0 - CP[j, 15])
        ramp = 1.0                                                   # drive ramp-in (rampT) [G]
        if nRamp > 0 and is_ < nRamp:
            ramp = is_ / nRamp
        if not settle:
            for i in range(N):
                if np.random.random() < pbg * ramp:
                    gE[i] += bgW
        for i in range(N):
            gIn[i] *= dIn
        if inOn:
            for i in range(N):
                if CP[i, 18] > 0:
                    gIn[i] += CP[i, 16] * np.random.poisson(CP[i, 18] * ramp)

        # extracellular grid, every nK steps
        if it % nK == 0 and not frozen:
            for i in range(N):
                rK[i] = RaK[i] / nK; rNa[i] = RaNa[i] / nK
                RaK[i] = 0.0; RaNa[i] = 0.0
            if settle:
                if it == nSet and stimType == 0 and nT0 == 0:
                    for a in range(NG):
                        for b in range(NG):
                            if trig[a, b] and K[a, b] < bolus:
                                K[a, b] = bolus                 # one-off K+ perturbation
            else:
                hold = False
                if stimType == 1 and stimOn:
                    hold = True
                if stimType == 0 and nT0 > 0 and is_ == nT0:
                    hold = True
                t_s = is_ * dt / 1000.0
                _grid(K, Na, KB, Gl, Kn, Nn, tcross, rK, rNa, Wi, Wv, Wc, trig, t_s,
                      dtK, DK, DNa, dx, K0, Vup, Kmup, rRet, rBath, kb1, kb2, Kth, Ksl, Btot, nBuf, dtb,
                      thr, bolus, hold, openEdge, Na0, upH, is_ > nT0, Vrel)
            for i in range(N):
                Ko_i[i] = K[iy[i], ix[i]]
                Nao_i[i] = Na[iy[i], ix[i]]

        # recording
        if not settle:
            if is_ % recN == 0 and is_ // recN <= nRec:
                r = is_ // recN - 1
                for i in range(N):
                    Vrec[i, r] = V[i]; Korec[i, r] = Ko_i[i]; Naorec[i, r] = Nao_i[i]
                    Nairec[i, r] = Nai[i]; Kirec[i, r] = Ki[i]
            b_ = (is_ - 1) // recN
            if b_ < nRec and anyspk:
                for i in range(N):
                    if spk[i]:
                        spkc[i, b_] += 1
            if is_ % snapN == 0 and is_ // snapN <= nSnap:
                s = is_ // snapN - 1
                for a in range(NG):
                    for b in range(NG):
                        Ksnap[s, a, b] = K[a, b]; Nasnap[s, a, b] = Na[a, b]; Gsnap[s, a, b] = Gl[a, b]
                tSnap[s] = is_ * dt / 1000.0


def _connected(mask, seed):
    """Points of mask 4-connected to any seed point that is in mask (flood fill)."""
    out = np.zeros_like(mask)
    stack = list(zip(*np.nonzero(mask & seed)))
    for a, b in stack:
        out[a, b] = True
    n0, n1 = mask.shape
    while stack:
        a, b = stack.pop()
        for c, d in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
            if 0 <= c < n0 and 0 <= d < n1 and mask[c, d] and not out[c, d]:
                out[c, d] = True
                stack.append((c, d))
    return out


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

    C = cell_setup(P, net)
    V0 = C['V0']
    m, h, GT = rest_gates(C, V0, P['Ko0'])

    xc = (np.arange(NG) + 0.5) * dx
    XX, YY = np.meshgrid(xc, xc)
    d2 = (XX.ravel()[:, None] - net['x'][None, :]) ** 2 + (YY.ravel()[:, None] - net['y'][None, :]) ** 2
    Wk = np.exp(-d2 / (2 * k['sigma'] ** 2)); Wn = Wk / Wk.sum(1, keepdims=True)
    Wn[Wn < 1e-6] = 0.0
    Wc = (Wn > 0).sum(1).astype(np.int64)                             # sparse form for the kernel
    Wi = np.zeros((NG * NG, max(1, Wc.max())), np.int64); Wv = np.zeros((NG * NG, max(1, Wc.max())))
    for g in range(NG * NG):
        nz = np.nonzero(Wn[g])[0]; Wi[g, :nz.size] = nz; Wv[g, :nz.size] = Wn[g, nz]
    ix = np.clip((net['x'] // dx).astype(np.int64), 0, NG - 1)
    iy = np.clip((net['y'] // dx).astype(np.int64), 0, NG - 1)
    K = np.full((NG, NG), float(P['Ko0'])); Na = np.full((NG, NG), float(P['Nao0']))
    k2 = k['kb2'] / (1 + np.exp((P['Ko0'] - k['Kth']) / -k['Kslope'])); r = k2 * P['Ko0'] / k['kb1']
    KB = np.full((NG, NG), k['Btot'] * r / (1 + r))                    # buffer at equilibrium
    Gl = np.zeros((NG, NG))                                            # delayed glial K+ store (optional, [G])
    trig = ((XX - k['trigX']) ** 2 + (YY - k['trigY']) ** 2) <= k['trigR'] ** 2
    tcross = np.full((NG, NG), np.nan)
    nBuf = max(1, int(math.ceil(P['dtK'] / 0.1)))

    # external Poisson input (per cell); nS -> mS/cm2 and nA -> uA/cm2 via the Pospischil area pi d L
    inp = P['inp']
    area = np.pi * (P['cellD'][ty] * 1e-4) ** 2                       # cm2 (cylinder side, L = d)
    tgt = P['inLayerW'][ly] * P['inTypeW'][ty]
    CPd = dict(C, Udep=np.where(ty == 0, P['Udep'][0], P['Udep'][1]),
               wIn=inp['w'] * 1e-6 / area * tgt, Idc=inp['dc'] * 1e-3 / area * tgt,
               lamIn=inp['rate'] * dt / 1000 * (tgt > 0), Imax=C['Imax'] * P['pumpScale'])
    inDisc = (net['x'] - k['trigX']) ** 2 + (net['y'] - k['trigY']) ** 2 <= k['trigR'] ** 2
    stimType = int(k.get('stim', 0))
    CPd['Istim'] = np.where(inDisc & (stimType == 2), k.get('stimI', 0.0) * 1e-3 / area, 0.0)
    CPd['pumpStim'] = np.where(inDisc & (stimType == 3), 0.0, 1.0)
    nStim = int(round(k.get('stimDur', 0.0) * 1e3 / dt)) if stimType > 0 else 0
    nT0 = nK * int(round(k.get('stimT0', 0.0) * 1e3 / dt / nK))        # stimulus onset (s after settling)
    CP = f64(np.stack([np.broadcast_to(CPd[nm], (N,)) for nm in CP_NAMES], 1))
    nInOn = int(round(inp['start'] * 1e3 / dt)); nInOff = int(round(inp['stop'] * 1e3 / dt))
    nm = P['nmda']
    SVcm = P['SVi'] * 1e4                                             # um-1 -> cm-1
    I = np.array([nSet, nSim, nK, recN, nRec, snapN, nSnap, NG, nInOn, nInOff, nBuf, nStim, stimType, nT0], np.int64)
    S = f64([dt, P['Cm'], P['ECa'], P['Egaba'], C['aNa'], P['spkThr'], P['mut']['lateFrac'],
             np.exp(-dt / P['synTauE']), np.exp(-dt / P['synTauI']), np.exp(-dt / inp['tau']),
             P['tauRec'], P['bgRate'] * dt / 1000, P['bgW'], P['dtK'], k['D'], k['DNa'], dx,
             P['KmK'], P['KmNa'], k['Btot'], k['kb1'], k['kb2'], k['Kth'], k['Kslope'], k['thr'], k['bolus'],
             SVcm / F / 1000, SVcm / P['ISVF'] / F / 1000, P['Mg'],
             nm['tauAct'], nm['Kha'], nm['Ksa'], nm['tauDes'], nm['Khi'], nm['Ksi'], float(P['ghk']),
             k.get('Vup', 0.0) / 1000.0, k.get('Kmup', 10.0),
             1.0 / (k['tauBath'] * 1000.0) if k.get('tauBath', 0.0) > 0 else 0.0, P['Ko0'],
             1.0 / (k['tauRet'] * 1000.0) if k.get('tauRet', 0.0) > 0 else 0.0,
             float(int(round(P.get('rampT', 0.0) * 1e3 / dt))), float(k.get('openEdge', 1)), P['Nao0'],
             float(k.get('upHill', 2.0)), 0.0,
             float(P['naSlow']['V12']), float(P['naSlow']['k']), float(P['naSlow']['tau']),
             float(P.get('kcc2', 1)), k.get('Vrel', 0.0) / 1000.0])
    V = f64(V0.copy()); Nai = np.full(N, float(P['Nai0'])); Ki = np.full(N, float(P['Ki0']))
    Ko_i = np.full(N, float(P['Ko0'])); Nao_i = np.full(N, float(P['Nao0']))
    st = [V, Nai, Ki, Ko_i, Nao_i, f64(m), f64(h), f64(GT), np.zeros(N), np.zeros(N), np.zeros(N), np.ones(N),
          np.zeros(N), np.zeros(N), K, Na, KB, Gl, tcross]
    rec = [np.zeros((N, nRec), np.float32) for _ in range(5)]
    spkc = np.zeros((N, nRec), np.uint16)
    Ksnap = np.zeros((nSnap, NG, NG), np.float32); Nasnap = np.zeros((nSnap, NG, NG), np.float32)
    Gsnap = np.zeros((nSnap, NG, NG), np.float32)
    tSnap = np.zeros(nSnap)
    chan = [f64(C['GNa']), f64(C['dVa']), f64(C['dVi']), f64(C['tauI']), f64(C['recS'])]
    tail = [f64(net['WE']), f64(net['WI']), Wi, f64(Wv), Wc, ix, iy, np.ascontiguousarray(trig)]

    # ---- pump calibration under drive (pumpCal s, 0 = off) [G]: with the full drive on and all
    # concentrations and the grid held at rest, measure each neuron's mean Na+ influx and size
    # its pump (Imax) so that it carries that influx at resting [Na]i, [K]o. The network then
    # starts at its driven steady state instead of drifting there by loading Na+.
    calT = float(P.get('pumpCal', 0.0))
    C['Imax_rest'] = C['Imax'].copy()
    ImaxCal = P.get('_ImaxCal')                  # from calibrate_pumps(): reuse, e.g. across variants
    if ImaxCal is not None and calT > 0:
        if len(ImaxCal) != N:
            raise ValueError('_ImaxCal does not match the network size')
        CP[:, 14] = np.asarray(ImaxCal, float) * P['pumpScale']
        C['Imax'] = np.asarray(ImaxCal, float).copy()
    elif calT > 0:
        A0 = (1 + P['KmK'] / P['Ko0']) ** -2 * (1 + P['KmNa'] / P['Nai0']) ** -3
        Ic = I.copy(); Ic[0] = 0; Ic[4] = 0; Ic[6] = 0; Ic[11] = 0; Ic[12] = -1; Ic[13] = 0
        Sc = S.copy(); Sc[41] = 0.0; Sc[45] = 1.0
        nW = int(round(2000 / dt)); nM = int(round(calT * 1e3 / dt))
        # each pass: pump Ip (at rest concentrations) -> f(Ip) = Na+ influx / 3 it lets through;
        # solve Ip = f(Ip) per neuron by secant (f falls with Ip: a bigger pump hyperpolarises)
        hist = []
        for it_ in range(int(P.get('pumpCalIter', 4))):
            stc = [a.copy() for a in st]
            _seed(int(P['seed']) + 7919)
            _kernel(0, nW, Ic, Sc, CP, *chan, *stc, *rec, spkc, Ksnap, Nasnap, Gsnap, tSnap, *tail)
            stc[12][:] = 0.0; stc[13][:] = 0.0                       # RaK, RaNa
            _kernel(nW, nW + nM, Ic, Sc, CP, *chan, *stc, *rec, spkc, Ksnap, Nasnap, Gsnap, tSnap, *tail)
            Ipc = CP[:, 14] * A0                                     # pump current during calibration
            JNa = stc[13] / nM - 3 * Ipc; JK = stc[12] / nM + 2 * Ipc  # non-pump fluxes (outward +)
            f = -JNa / 3
            hist.append((Ipc.copy(), f))
            if len(hist) == 1:
                Ip = f
            else:
                (x0, f0), (x1, f1) = hist[-2], hist[-1]
                dx_ = x1 - x0
                m = np.where(np.abs(dx_) > 1e-6, (f1 - f0) / np.where(np.abs(dx_) > 1e-6, dx_, 1), 0.0)
                m = np.clip(m, -5.0, 0.0)
                Ip = x1 + (f1 - x1) / (1 - m)
            Ip = np.maximum(Ip, 0.1 * C['Ipump0'])
            CP[:, 14] = Ip / A0 * P['pumpScale']
        C.update(Imax=CP[:, 14] / P['pumpScale'], calJNa=JNa, calJK=JK, calIp=Ip, calRes=f - Ipc,
                 calKimb=JK - 2 * Ipc)
        spkc[:] = 0
    if P.get('_calOnly', False):
        return C['Imax'].copy()

    _seed(int(P['seed']))                                  # numba RNG: Poisson input, background
    report = int(round(1e3 / dt))                          # progress / cancel check every simulated second
    nTot = nSet + nSim
    it = 0
    names = ['V', 'Nai', 'Ki', 'Ko_i', 'Nao_i', 'm', 'h', 'GT', 'gE', 'gI', 'gIn', 'xres', 'RaK', 'RaNa',
             'K', 'Na', 'KB', 'Gl', 'tcross']
    while it < nTot:
        it1 = min(nTot, it + report)
        _kernel(it, it1, I, S, CP, *chan, *st, *rec, spkc, Ksnap, Nasnap, Gsnap, tSnap, *tail)
        it = it1
        if progress is not None and it > nSet:
            progress((it - nSet) / nSim)
        if monitor is not None and it > nSet:                # diagnostics: live state once per simulated second
            monitor((it - nSet) * dt / 1000, dict(zip(names, st)), dict(net=net, ix=ix, iy=iy, Wn=Wn, C=C, xc=xc))

    Vrec, Korec, Naorec, Nairec, Kirec = rec
    r = np.hypot(XX - k['trigX'], YY - k['trigY'])
    ok = ~np.isnan(tcross) & (r > k['trigR'] + 0.1) & _connected(~np.isnan(tcross), trig)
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
    cell = {kk: C[kk] for kk in ('V0', 'gleak', 'Eleak', 'gNaL', 'gKL', 'gFix', 'EFix', 'ICa0', 'Imax', 'Ipump0',
                                  'gNaP', 'gKA', 'gNMDA', 'Imax_rest', 'calJNa', 'calJK', 'calIp', 'calKimb', 'calRes') if kk in C}
    return dict(label=label, net=net, V=Vrec, Ko=Korec, Nao=Naorec, Nai=Nairec, Ki=Kirec, spk=spkc,
                Ksnap=Ksnap, Nasnap=Nasnap, Gsnap=Gsnap, KB=KB.copy(), tSnap=tSnap,
                tcross=tcross, speed=speed, nfront=int(ok.sum()), xc=xc, t=t, onset=onset,
                frontR=r[ok], frontT=tcross[ok], rate=rate, rateLT=rateLT, cell=cell, P=P)


def calibrate_pumps(P):
    """Per-neuron calibrated pump Imax (uA/cm2, before pumpScale) for P's network, or None if
    pumpCal is 0. Pass the result as P['_ImaxCal'] to skip calibration in run_model, e.g. to
    give every variant the same pumps (calibrated on the wild type)."""
    if float(P.get('pumpCal', 0.0)) <= 0:
        return None
    Q = dict(P, _calOnly=True, _ImaxCal=None, T=max(P['dtK'] * 2 / 1000, 0.01))
    return run_model(Q, 'calibration')


def describe_cells(P):
    """Resting potential, leak split and pump for each cell type (no SCN5A variant)."""
    net = dict(N=4, type=np.arange(4), layer=np.array([2, 2, 2, 2]))
    C = cell_setup(P, net)
    rows = []
    for c in range(4):
        rows.append(f"{TYPES[c]:<4} V0 {C['V0'][c]:7.2f} mV | gleak {C['gleak'][c]:.4f} = NaL {C['gNaL'][c]:.4f}"
                    f" + KL {C['gKL'][c]:.4f} + fix {C['gFix'][c]:.4f} | Ca at rest {C['ICa0'][c]:.4f} | "
                    f"pump at rest {C['Ipump0'][c]:.3f}, Imax {C['Imax'][c]:.2f} uA/cm2 | "
                    f"gNaP {C['gNaP'][c]:.3f} gKA {C['gKA'][c]:.3f} gNMDA {C['gNMDA'][c]:.3f}")
    return '\n'.join(rows)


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
    P.update(T=0.02, tSettle=0.01, recDt=10.0, snapDt=10.0, layerN=np.array([2, 2, 2, 2, 2]), pumpCal=0.0)
    P['k']['NG'] = 8                                   # (same compiled kernel as with calibration)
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
