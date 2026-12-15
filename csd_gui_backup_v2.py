#!/usr/bin/env python3
"""
csd_gui_backup_v2.py - Cortical spreading depression in 100 Hodgkin-Huxley point neurons
(5 layers; E, PV, SST, VIP) coupled through extracellular K+ on a 2D cortical
square, with an SCN5A-type Na+ channel pool whose properties can be altered.

Run:   python csd_gui_backup_v2.py
Needs: numpy, matplotlib, PyQt5, numba   (conda env CSD_Sim); model code is in csd_model_backup_v2.py
Version 2: the original GUI and model plus the sourced cell types (Pospischil 2008), layer
composition and SCN5A shares (HPA); see the csd_model_backup_v2.py header.

How to use
  1. Set parameters on the left (defaults are the tuned first draft).
  2. Edit the variant table: each row is one simulation (Na-channel change).
     Row 1 = wild type, row 2 = peak Na current 0.5x on the SCN5A pool.
  3. Run. Results appear in the tabs on the right:
       Top-down   K+ field, excitatory and inhibitory Vm; slider / play
       Arrival    when [K+]o and each cell's depolarisation first arrives
       Time       layer-mean Vm, raster, local K+, wave-front fit
       Compare    front speed and recruitment across variants
  Each plot has the matplotlib toolbar (zoom, save PNG).

Model notes
  - Pospischil-style HH point neurons; Ohmic currents with Nernst potentials
    from tracked [Na]i, [K]i and the local [K]o (so E_K moves). Na/K pump,
    Kager-style K+ buffer, glial uptake, 2D K+ diffusion.
  - Connectivity: Campagnola 2022 supplement (human pooled probabilities,
    Gaussian range sigma 130 um as a difference of Gaussians; SST/VIP pattern is
    mouse-derived). Range is rescaled and amplitude calibrated to a target
    in-degree because 100 cells stand in for a dense sheet.
  - External drive: independent Poisson trains of AMPA-like conductance events
    (nS, plus optional DC in nA) into cells selected by layer and type weights
    (default L4 E only). Units follow Pospischil 2008: nS/nA are converted to
    per-area values with each cell's membrane area, a cylinder with L = d.
  - Every number marked [G] in default_params is an educated guess.
"""
import sys, os, copy, pickle, time, traceback
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PyQt5 import QtCore, QtWidgets, QtGui
import matplotlib
matplotlib.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8})
from matplotlib.figure import Figure
try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar
except ImportError:                                   # older matplotlib
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar

from csd_model_backup_v2 import (RTF, F, TYPES, LAYERS, Cancelled, default_params, run_model,
                       run_job, pool_init, warmup)


# =============================================================================
#  BACKGROUND WORKER
# =============================================================================
class Worker(QtCore.QThread):
    progress = QtCore.pyqtSignal(float, str)
    done = QtCore.pyqtSignal(list)
    failed = QtCore.pyqtSignal(str)

    """Runs the variants. With nproc > 1 and several variants, each variant runs in its
    own process (one CPU core each); otherwise they run one after another in this thread."""

    def __init__(self, jobs, nproc=1):
        super().__init__()
        self.jobs = jobs
        self.nproc = max(1, min(int(nproc), len(jobs)))
        self._cancel = False
        self._cancel_ev = None

    def cancel(self):
        self._cancel = True
        if self._cancel_ev is not None:
            self._cancel_ev.set()

    def run(self):
        try:
            outs = self._run_pool() if self.nproc > 1 else self._run_serial()
            if self._cancel:
                raise Cancelled()
            self.done.emit(outs)
        except Cancelled:
            self.failed.emit('Cancelled')
        except Exception:
            self.failed.emit(traceback.format_exc())

    def _run_serial(self):
        outs, n = [], len(self.jobs)
        for i, (label, P) in enumerate(self.jobs):
            def cb(frac, i=i, label=label):
                if self._cancel:
                    raise Cancelled()
                self.progress.emit((i + frac) / n, f'{label}: {frac * 100:.0f}%  (variant {i + 1} of {n})')
            outs.append(run_model(P, label, cb))
        return outs

    def _run_pool(self):
        n = len(self.jobs)
        self.progress.emit(0.0, 'Preparing compiled model...')
        warmup()                                   # compile/cache once here, so workers just load it
        ctx = mp.get_context('spawn')
        prog = ctx.Array('d', n, lock=False)
        self._cancel_ev = ctx.Event()
        if self._cancel:
            self._cancel_ev.set()
        with ProcessPoolExecutor(self.nproc, mp_context=ctx, initializer=pool_init,
                                 initargs=(prog, self._cancel_ev)) as ex:
            futs = [ex.submit(run_job, i, label, P) for i, (label, P) in enumerate(self.jobs)]
            while not all(f.done() for f in futs):
                self.msleep(250)
                fr = [prog[i] for i in range(n)]
                msg = '   '.join(f'{lab}: {fr[i] * 100:.0f}%' for i, (lab, _) in enumerate(self.jobs))
                self.progress.emit(sum(fr) / n, f'{msg}   ({self.nproc} processes)')
                if self._cancel:
                    for f in futs:
                        f.cancel()
            if self._cancel:
                raise Cancelled()
            return [f.result() for f in futs]       # re-raises a worker's exception


# =============================================================================
#  PLOTS
# =============================================================================
def _remove_contour(cs):
    try:
        cs.remove()
    except Exception:
        for c in getattr(cs, 'collections', []):
            c.remove()


class PlotTab(QtWidgets.QWidget):
    def __init__(self, figsize=(12, 6.5)):
        super().__init__()
        self.fig = Figure(figsize=figsize, constrained_layout=True)
        self.canvas = Canvas(self.fig)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(Toolbar(self.canvas, self))
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.canvas)
        lay.addWidget(self.scroll, 1)

    def set_min_height(self, px):
        self.canvas.setMinimumHeight(int(px))


class TopDownTab(QtWidgets.QWidget):
    """Interactive top-down view: K+ field, excitatory Vm, inhibitory Vm."""
    METRICS = {'Instantaneous': (1, 'mean'), 'Mean over 100 ms': (10, 'mean'),
               'Max over 100 ms': (10, 'max'), 'Mean over 1 s': (100, 'mean')}

    def __init__(self):
        super().__init__()
        self.outs = []
        self.fig = Figure(figsize=(13, 5), constrained_layout=True)
        self.canvas = Canvas(self.fig)
        top = QtWidgets.QHBoxLayout()
        self.cmbVar = QtWidgets.QComboBox(); self.cmbVar.setMinimumWidth(230); self.cmbVar.currentIndexChanged.connect(self.rebuild)
        self.cmbMet = QtWidgets.QComboBox(); self.cmbMet.addItems(list(self.METRICS)); self.cmbMet.currentIndexChanged.connect(self.refresh)
        self.chkFront = QtWidgets.QCheckBox('K+ front (15 mM)'); self.chkFront.setChecked(True); self.chkFront.toggled.connect(self.refresh)
        top.addWidget(QtWidgets.QLabel('Variant')); top.addWidget(self.cmbVar)
        top.addWidget(QtWidgets.QLabel('Vm shown as')); top.addWidget(self.cmbMet)
        top.addWidget(self.chkFront); top.addStretch(1)
        bot = QtWidgets.QHBoxLayout()
        self.btnPlay = QtWidgets.QPushButton('Play'); self.btnPlay.setCheckable(True); self.btnPlay.toggled.connect(self.toggle_play)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.slider.valueChanged.connect(self.refresh)
        self.lblT = QtWidgets.QLabel('t = 0.0 s'); self.lblT.setMinimumWidth(80)
        bot.addWidget(self.btnPlay); bot.addWidget(self.slider, 1); bot.addWidget(self.lblT)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top); lay.addWidget(Toolbar(self.canvas, self)); lay.addWidget(self.canvas, 1); lay.addLayout(bot)
        self.timer = QtCore.QTimer(self); self.timer.setInterval(120); self.timer.timeout.connect(self.step)
        self.axes = None

    def set_outs(self, outs):
        self.outs = outs
        self.cmbVar.blockSignals(True)
        self.cmbVar.clear(); self.cmbVar.addItems([o['label'] for o in outs])
        self.cmbVar.blockSignals(False)
        self.rebuild()

    def rebuild(self):
        if not self.outs:
            return
        o = self.outs[max(0, self.cmbVar.currentIndex())]
        net = o['net']; L = o['P']['L']; self.isE = net['type'] == 0
        self.fig.clf()
        a1, a2, a3 = self.fig.subplots(1, 3)
        self.axes = (a1, a2, a3)
        self.im = a1.imshow(o['Ksnap'][0], origin='lower', extent=[0, L, 0, L], vmin=0, vmax=60, cmap='hot')
        a1.plot(net['x'][self.isE], net['y'][self.isE], 'w.', ms=4)
        a1.plot(net['x'][~self.isE], net['y'][~self.isE], 'c^', ms=4)
        a1.set_title('[K$^+$]$_o$ (mM)')
        self.fig.colorbar(self.im, ax=a1, fraction=0.046, pad=0.04)
        self.scE = a2.scatter(net['x'][self.isE], net['y'][self.isE], s=48, c=np.zeros(self.isE.sum()), vmin=-80, vmax=0, cmap='viridis')
        self.scI = a3.scatter(net['x'][~self.isE], net['y'][~self.isE], s=95, marker='^', c=np.zeros((~self.isE).sum()), vmin=-80, vmax=0, cmap='viridis')
        for a, ttl in ((a2, 'Excitatory V$_m$ (mV)'), (a3, 'Inhibitory V$_m$ (mV)')):
            a.set_xlim(0, L); a.set_ylim(0, L); a.set_aspect('equal'); a.set_title(ttl)
        self.fig.colorbar(self.scI, ax=a3, fraction=0.046, pad=0.04, label='mV')
        for a in self.axes:
            a.set_xlabel('x (mm)')
        a1.set_ylabel('y (mm)')
        self.cont = []
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(o['tSnap']) - 1); self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.refresh()

    def refresh(self):
        if not self.outs or self.axes is None:
            return
        o = self.outs[max(0, self.cmbVar.currentIndex())]
        s = self.slider.value(); t = o['tSnap'][s]
        w, how = self.METRICS[self.cmbMet.currentText()]
        ri = min(o['V'].shape[1] - 1, int(round(t / (o['P']['recDt'] / 1000))) - 1)
        seg = o['V'][:, max(0, ri - w + 1):ri + 1]
        v = seg.mean(1) if how == 'mean' else seg.max(1)
        self.im.set_data(o['Ksnap'][s])
        self.scE.set_array(v[self.isE]); self.scI.set_array(v[~self.isE])
        for c in self.cont:
            _remove_contour(c)
        self.cont = []
        Kf = o['Ksnap'][s]; thr = o['P']['k']['thr']
        if self.chkFront.isChecked() and Kf.max() > thr > Kf.min():
            for a in self.axes:
                self.cont.append(a.contour(o['xc'], o['xc'], Kf, levels=[thr], colors='w' if a is self.axes[0] else 'k', linewidths=1.2, linestyles='--'))
        self.lblT.setText(f't = {t:.1f} s')
        self.canvas.draw_idle()

    def toggle_play(self, on):
        self.btnPlay.setText('Pause' if on else 'Play')
        if on:
            if self.slider.value() >= self.slider.maximum():
                self.slider.setValue(0)
            self.timer.start()
        else:
            self.timer.stop()

    def step(self):
        if self.slider.value() >= self.slider.maximum():
            self.btnPlay.setChecked(False)
        else:
            self.slider.setValue(self.slider.value() + 1)


def draw_arrival(fig, outs):
    fig.clf()
    n = len(outs)
    axs = fig.subplots(n, 3, squeeze=False)
    for r, o in enumerate(outs):
        net = o['net']; L = o['P']['L']; E = net['type'] == 0; T = o['P']['T']
        a = axs[r, 0]
        im = a.imshow(o['tcross'], origin='lower', extent=[0, L, 0, L], vmin=0, vmax=T, cmap='viridis_r')
        a.set_title(f"{o['label']}\n[K$^+$]$_o$ > {o['P']['k']['thr']:.0f} mM first reached (s)", fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046)
        for j, (sel, mk, sz, ttl) in enumerate(((E, 'o', 40, 'Excitatory'), (~E, '^', 70, 'Inhibitory'))):
            a = axs[r, 1 + j]
            ok = ~np.isnan(o['onset']) & sel
            a.scatter(net['x'][sel & ~ok], net['y'][sel & ~ok], s=sz, marker=mk, c='0.85', edgecolors='0.5', linewidths=0.8)
            sc = a.scatter(net['x'][ok], net['y'][ok], s=sz, marker=mk, c=o['onset'][ok], vmin=0, vmax=T, cmap='viridis_r')
            a.set_xlim(0, L); a.set_ylim(0, L); a.set_aspect('equal')
            a.set_title(f'{ttl}: depolarisation onset (s)\n(grey = never depolarised)', fontsize=9)
            fig.colorbar(sc, ax=a, fraction=0.046)


def draw_time(fig, o):
    fig.clf()
    net = o['net']; E = net['type'] == 0
    (a1, a2), (a3, a4) = fig.subplots(2, 2)
    for l in range(5):
        a1.plot(o['t'], o['V'][net['layer'] == l].mean(0), lw=1.3, label=LAYERS[l])
    a1.set_xlabel('time (s)'); a1.set_ylabel('mean V$_m$ (mV)'); a1.legend(fontsize=8); a1.set_title('Mean V$_m$ by layer')
    order = np.lexsort((net['type'], net['layer']))
    a2.imshow(o['spk'][order] > 0, aspect='auto', cmap='Greys', extent=[0, o['t'][-1], net['N'], 0], interpolation='nearest')
    a2.set_xlabel('time (s)'); a2.set_ylabel('neuron (sorted by layer, type)'); a2.set_title('Spike raster (10 ms bins)')
    if 'rateLT' in o:                                       # mean rate per layer x type over the run
        txt = 'Hz     ' + '  '.join(f'{t:>5}' for t in TYPES) + '\n' + '\n'.join(
            f'{LAYERS[l]:<5}' + '  '.join('    -' if np.isnan(v) else f'{v:5.1f}' for v in o['rateLT'][l]) for l in range(5))
        a2.text(1.02, 1.0, txt, transform=a2.transAxes, va='top', ha='left', family='monospace', fontsize=7)
    a3.plot(o['t'], o['Ko'][E].mean(0), 'k', lw=1.3, label='E'); a3.plot(o['t'], o['Ko'][~E].mean(0), 'r', lw=1.3, label='I')
    a3.set_xlabel('time (s)'); a3.set_ylabel('[K$^+$]$_o$ at neurons (mM)'); a3.legend(fontsize=8); a3.set_title('Local extracellular K$^+$')
    a4.scatter(o['frontT'], o['frontR'], s=4)
    a4.set_xlabel('first time [K$^+$]$_o$ above threshold (s)'); a4.set_ylabel('distance from perturbation (mm)')
    a4.set_title(f"Front speed {o['speed']:.2f} mm/min (target 2-5)" if np.isfinite(o['speed']) else 'No propagating front')
    fig.suptitle(o['label'], fontsize=10)


def draw_compare(fig, outs):
    fig.clf()
    a1, a2, a3 = fig.subplots(1, 3)
    names = [o['label'] for o in outs]
    sp = [o['speed'] if np.isfinite(o['speed']) else 0 for o in outs]
    bars = a1.bar(range(len(outs)), sp, color=[f'C{i}' for i in range(len(outs))])
    a1.set_xticks(range(len(outs))); a1.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
    a1.set_ylabel('CSD front speed (mm/min)'); a1.set_title('Front speed')
    for b, v in zip(bars, sp):
        a1.text(b.get_x() + b.get_width() / 2, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    for i, o in enumerate(outs):
        if o['frontR'].size >= 10:
            bins = np.linspace(o['P']['k']['trigR'] + 0.1, o['frontR'].max(), 25)
            idx = np.digitize(o['frontR'], bins)
            xs = [o['frontT'][idx == j].mean() for j in range(1, len(bins)) if (idx == j).any()]
            ys = [0.5 * (bins[j - 1] + bins[j]) for j in range(1, len(bins)) if (idx == j).any()]
            a2.plot(xs, ys, lw=2, label=o['label'], color=f'C{i}')
        E = o['net']['type'] == 0
        on = np.sort(o['onset'][E & ~np.isnan(o['onset'])])
        a3.plot(on, np.arange(1, on.size + 1) / E.sum(), lw=2, label=o['label'], color=f'C{i}')
    a2.set_xlabel('time (s)'); a2.set_ylabel('distance from perturbation (mm)'); a2.set_title('Front position'); a2.legend(fontsize=8)
    a3.set_xlabel('depolarisation onset (s)'); a3.set_ylabel('fraction of excitatory cells'); a3.set_title('Recruitment of excitatory cells'); a3.legend(fontsize=8)


# =============================================================================
#  MAIN WINDOW
# =============================================================================
# (group, key, label, kind, min, max, step, decimals)   key syntax: 'a', 'a.b', 'a[i]'
SPEC = [
    ('Simulation', 'T', 'Duration (s)', 'f', 5, 200, 5, 0),
    ('Simulation', 'seed', 'Random seed', 'i', 0, 9999, 1, 0),
    ('Simulation', 'snapDt', 'Snapshot every (ms)', 'f', 100, 5000, 100, 0),
    ('K+ perturbation (applied once at start)', 'k.bolus', 'Peak [K+]o (mM)', 'f', 5, 150, 5, 1),
    ('K+ perturbation (applied once at start)', 'k.trigR', 'Disc radius (mm)', 'f', 0.05, 1.0, 0.05, 2),
    ('K+ perturbation (applied once at start)', 'k.trigX', 'Disc centre x (mm)', 'f', 0, 2, 0.1, 2),
    ('K+ perturbation (applied once at start)', 'k.trigY', 'Disc centre y (mm)', 'f', 0, 2, 0.1, 2),
    ('K+ tissue', 'alpha', 'Extracellular fraction', 'f', 0.02, 0.4, 0.01, 3),
    ('K+ tissue', 'k.Bmax', 'Buffer capacity (mM)', 'f', 0, 500, 5, 1),
    ('K+ tissue', 'k.Vup', 'Glial uptake (mM/ms)', 'f', 0, 0.02, 0.0005, 4),
    ('K+ tissue', 'k.sigma', 'Release kernel width (mm)', 'f', 0.05, 1.0, 0.05, 2),
    ('K+ tissue', 'k.D', 'K+ diffusion (mm2/ms)', 'f', 0, 1e-5, 1e-7, 9),
    ('K+ tissue', 'k.thr', 'Front threshold (mM)', 'f', 5, 40, 1, 1),
    ('Poisson input (per target cell)', 'inp.rate', 'Rate (Hz)', 'f', 0, 50000, 100, 0),
    ('Poisson input (per target cell)', 'inp.w', 'Event conductance (nS)', 'f', 0, 50, 0.1, 2),
    ('Poisson input (per target cell)', 'inp.tau', 'Decay tau (ms)', 'f', 0.5, 50, 0.5, 1),
    ('Poisson input (per target cell)', 'inp.dc', 'DC current (nA)', 'f', -2, 2, 0.01, 3),
    ('Poisson input (per target cell)', 'inp.start', 'Start (s)', 'f', 0, 1000, 1, 1),
    ('Poisson input (per target cell)', 'inp.stop', 'Stop (s)', 'f', 0, 1000, 1, 1),
    ('Network', 'targetInDeg', 'Target in-degree', 'f', 1, 40, 1, 1),
    ('Network', 'connScale', 'Range multiplier', 'f', 1, 20, 0.5, 1),
    ('Network', 'bgRate', 'Background drive (Hz)', 'f', 0, 3000, 50, 0),
    ('Network', 'thick', 'Cortical thickness (mm)', 'f', 1, 5, 0.1, 2),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[0]', 'E', 'f', 0, 1, 0.0005, 4),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[1]', 'PV', 'f', 0, 1, 0.0005, 4),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[2]', 'SST', 'f', 0, 1, 0.0005, 4),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[3]', 'VIP', 'f', 0, 1, 0.0005, 4),
]
LISTS = [('Poisson input (per target cell)', 'inLayerW', 'Layer weights (L1/2,L3,L4,L5,L6)', float, 5),
         ('Poisson input (per target cell)', 'inTypeW', 'Type weights (E,PV,SST,VIP)', float, 4),
         ('Poisson input (per target cell)', 'cellD', 'Cell diameter um, L=d (E,PV,SST,VIP)', float, 4),
         ('Layers', 'layerN', 'Neurons per layer (L1/2,L3,L4,L5,L6)', int, 5),
         ('Layers', 'scn5aLayerW', 'SCN5A layer weights', float, 5),
         ('Cell types (Pospischil 2008)', 'gleak', 'gleak mS/cm2 (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'Eleak', 'Eleak mV (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'gNa', 'gNa mS/cm2 (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'VT', 'VT mV (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'gK', 'gKd mS/cm2 (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'gM', 'gM mS/cm2 (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'tauMax', 'IM tau max ms (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'gT', 'gT mS/cm2 (E,PV,SST,VIP)', float, 4),
         ('Cell types (Pospischil 2008)', 'Vx', 'IT shift Vx mV (E,PV,SST,VIP)', float, 4)]
VCOLS = [('name', 'Variant'), ('peakScale', 'Peak current x'), ('mutFrac', 'Altered share of SCN5A pool'),
         ('scn5aScale', 'SCN5A share x'), ('dVact', 'Activation shift (mV)'), ('dVinact', 'Inactivation shift (mV)'),
         ('tauInactScale', 'Inactivation tau x'), ('lateFrac', 'Late current'), ('recScale', 'Recovery rate x')]
VDEFAULT = [['Wild type', 1, 0, 1, 0, 0, 1, 0, 1],
            ['Peak Na 0.5x (SCN5A pool)', 0.5, 1, 1, 0, 0, 1, 0, 1]]


def set_path(P, key, val):
    if '[' in key:
        name, idx = key[:-1].split('[')
        P[name][int(idx)] = val
    elif '.' in key:
        a, b = key.split('.')
        P[a][b] = val
    else:
        P[key] = val


def get_path(P, key):
    if '[' in key:
        name, idx = key[:-1].split('[')
        return P[name][int(idx)]
    if '.' in key:
        a, b = key.split('.')
        return P[a][b]
    return P[key]


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('CSD in HH point neurons: K+ wave and Na+ channel variants')
        self.resize(1500, 900)
        self.outs = []; self.worker = None; self.widgets = {}; self.lists = {}
        defaults = default_params()

        # ---- left panel -------------------------------------------------------
        left = QtWidgets.QWidget(); lv = QtWidgets.QVBoxLayout(left)
        groups = {}
        for g, key, label, kind, lo, hi, step, dec in SPEC:
            if g not in groups:
                box = QtWidgets.QGroupBox(g); groups[g] = QtWidgets.QFormLayout(box); lv.addWidget(box)
            w = QtWidgets.QSpinBox() if kind == 'i' else QtWidgets.QDoubleSpinBox()
            if kind == 'f':
                w.setDecimals(dec)
            w.setRange(lo, hi); w.setSingleStep(step); w.setValue(get_path(defaults, key))
            w.setKeyboardTracking(False)
            groups[g].addRow(label, w); self.widgets[key] = w
        for g, key, label, typ, n in LISTS:
            if g not in groups:
                box = QtWidgets.QGroupBox(g); groups[g] = QtWidgets.QFormLayout(box); lv.addWidget(box)
            e = QtWidgets.QLineEdit(','.join(str(typ(x)) for x in defaults[key]))
            groups[g].addRow(label, e); self.lists[key] = (e, typ, n, label)
        btnReset = QtWidgets.QPushButton('Reset parameters'); btnReset.clicked.connect(self.reset_params)
        lv.addWidget(btnReset); lv.addStretch(1)
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(left); scroll.setWidgetResizable(True); scroll.setMinimumWidth(330)

        # ---- variant table + run controls ---------------------------------------
        self.table = QtWidgets.QTableWidget(0, len(VCOLS))
        self.table.setHorizontalHeaderLabels([c[1] for c in VCOLS])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        for row in VDEFAULT:
            self.add_row(row)
        self.table.setColumnWidth(0, 230)
        for c in range(1, len(VCOLS)):
            self.table.setColumnWidth(c, 165)
        self.table.setMaximumHeight(120)
        bAdd = QtWidgets.QPushButton('Add variant'); bAdd.clicked.connect(self.add_copy)
        bDel = QtWidgets.QPushButton('Remove selected'); bDel.clicked.connect(self.del_row)
        self.btnRun = QtWidgets.QPushButton('Run all variants'); self.btnRun.clicked.connect(self.start)
        self.btnCancel = QtWidgets.QPushButton('Cancel'); self.btnCancel.setEnabled(False); self.btnCancel.clicked.connect(self.cancel)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1000)
        self.spnProc = QtWidgets.QSpinBox(); self.spnProc.setRange(1, max(1, os.cpu_count() or 1))
        self.spnProc.setValue(max(1, min(8, (os.cpu_count() or 2) - 1)))
        self.spnProc.setToolTip('Variants run in parallel, one per process (CPU core). 1 = one after another.')
        self.lblStatus = QtWidgets.QLabel('Ready. The first run after an install or code change compiles the model (~10-20 s).')
        self.lblStatus.setWordWrap(True)
        btns = QtWidgets.QHBoxLayout()
        for b in (bAdd, bDel): btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(QtWidgets.QLabel('Processes')); btns.addWidget(self.spnProc)
        for b in (self.btnRun, self.btnCancel): btns.addWidget(b)
        top = QtWidgets.QVBoxLayout()
        top.addWidget(QtWidgets.QLabel('Variants (edit cells directly; each row is one simulation with the same network and seed)'))
        top.addWidget(self.table); top.addLayout(btns); top.addWidget(self.bar); top.addWidget(self.lblStatus)
        topw = QtWidgets.QWidget(); topw.setLayout(top)

        # ---- result tabs -----------------------------------------------------------
        self.tabs = QtWidgets.QTabWidget()
        self.tTop = TopDownTab()
        self.tArr = PlotTab(); self.tTime = PlotTab(); self.tCmp = PlotTab()
        self.tabs.addTab(self.tTop, 'Top-down'); self.tabs.addTab(self.tArr, 'Arrival')
        self.tabs.addTab(self.tTime, 'Time courses'); self.tabs.addTab(self.tCmp, 'Compare')
        self.cmbTime = QtWidgets.QComboBox(); self.cmbTime.setMinimumWidth(230); self.cmbTime.currentIndexChanged.connect(self.draw_time_tab)
        self.tTime.layout().insertWidget(0, self.cmbTime)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical); right.addWidget(topw); right.addWidget(self.tabs)
        right.setStretchFactor(0, 0); right.setStretchFactor(1, 1); right.setSizes([260, 640])
        split = QtWidgets.QSplitter(); split.addWidget(scroll); split.addWidget(right); split.setStretchFactor(1, 1); split.setSizes([340, 1160])
        self.setCentralWidget(split)

        m = self.menuBar().addMenu('File')
        a1 = m.addAction('Save results...'); a1.triggered.connect(self.save_results)
        a2 = m.addAction('Load results...'); a2.triggered.connect(self.load_results)

    # ---- variant table ----------------------------------------------------------
    def add_row(self, vals):
        r = self.table.rowCount(); self.table.insertRow(r)
        for c, v in enumerate(vals):
            self.table.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))

    def add_copy(self):
        r = self.table.currentRow()
        r = self.table.rowCount() - 1 if r < 0 else r
        vals = [self.table.item(r, c).text() for c in range(self.table.columnCount())]
        vals[0] += ' (copy)'
        self.add_row(vals)

    def del_row(self):
        r = self.table.currentRow()
        if r >= 0 and self.table.rowCount() > 1:
            self.table.removeRow(r)

    # ---- parameters ----------------------------------------------------------------
    def reset_params(self):
        d = default_params()
        for key, w in self.widgets.items():
            w.setValue(get_path(d, key))
        for key, (e, typ, n, label) in self.lists.items():
            e.setText(','.join(str(typ(x)) for x in d[key]))

    def collect(self):
        P = default_params()
        for key, w in self.widgets.items():
            set_path(P, key, w.value())
        for key, (e, typ, n, label) in self.lists.items():
            vals = [typ(float(s)) for s in e.text().replace(' ', '').split(',') if s]
            if len(vals) != n:
                raise ValueError(f'{label}: need {n} comma-separated values')
            P[key] = np.array(vals)
        if P['layerN'].sum() < 5 or (P['layerN'] < 0).any():
            raise ValueError('Neurons per layer must be non-negative and sum to at least 5')
        P['k']['NG'] = int(P['k']['NG'])
        return P

    def jobs(self):
        base = self.collect(); jobs = []
        for r in range(self.table.rowCount()):
            row = [self.table.item(r, c).text() for c in range(self.table.columnCount())]
            v = dict(zip([c[0] for c in VCOLS], row))
            P = copy.deepcopy(base)
            P['mut'] = dict(peakScale=float(v['peakScale']), dVact=float(v['dVact']), dVinact=float(v['dVinact']),
                            tauInactScale=float(v['tauInactScale']), lateFrac=float(v['lateFrac']), recScale=float(v['recScale']))
            P['mutFrac'] = float(v['mutFrac']); P['scn5aScale'] = float(v['scn5aScale'])
            jobs.append((v['name'], P))
        return jobs

    # ---- run -----------------------------------------------------------------------------
    def start(self):
        try:
            jobs = self.jobs()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Check inputs', str(e)); return
        self.btnRun.setEnabled(False); self.btnCancel.setEnabled(True); self.bar.setValue(0)
        self.worker = Worker(jobs, self.spnProc.value())
        self.worker.progress.connect(self.on_progress); self.worker.done.connect(self.on_done); self.worker.failed.connect(self.on_failed)
        self.t0 = time.time(); self.worker.start()

    def cancel(self):
        if self.worker:
            self.worker.cancel(); self.lblStatus.setText('Cancelling...')

    def on_progress(self, frac, msg):
        self.bar.setValue(int(frac * 1000))
        self.lblStatus.setText(f'{msg}   elapsed {time.time() - self.t0:.0f} s')

    def on_failed(self, msg):
        self.btnRun.setEnabled(True); self.btnCancel.setEnabled(False)
        self.lblStatus.setText(msg.splitlines()[-1] if msg != 'Cancelled' else 'Cancelled')
        if msg != 'Cancelled':
            QtWidgets.QMessageBox.critical(self, 'Simulation failed', msg)

    def on_done(self, outs):
        self.btnRun.setEnabled(True); self.btnCancel.setEnabled(False); self.bar.setValue(1000)
        self.show_results(outs)
        sp = ', '.join(f"{o['label']}: {o['speed']:.2f}" if np.isfinite(o['speed']) else f"{o['label']}: no front" for o in outs)
        r = '; '.join(f"{o['label']}: " + ' '.join(f"{TYPES[c]} {o['rateLT'][2, c]:.1f}" for c in range(4) if np.isfinite(o['rateLT'][2, c]))
                      for o in outs if 'rateLT' in o)
        self.lblStatus.setText(f'Done in {time.time() - self.t0:.0f} s. Front speed (mm/min): {sp}\n'
                               f'L4 mean firing rate (Hz): {r}   (all layers/types: Time courses tab)')

    # ---- display ------------------------------------------------------------------------------
    def show_results(self, outs):
        self.outs = outs
        self.tTop.set_outs(outs)
        self.tArr.set_min_height(max(450, 330 * len(outs))); draw_arrival(self.tArr.fig, outs); self.tArr.canvas.draw_idle()
        self.cmbTime.blockSignals(True); self.cmbTime.clear(); self.cmbTime.addItems([o['label'] for o in outs]); self.cmbTime.blockSignals(False)
        self.draw_time_tab()
        draw_compare(self.tCmp.fig, outs); self.tCmp.canvas.draw_idle()
        self.tabs.setCurrentIndex(0)

    def draw_time_tab(self):
        if self.outs:
            draw_time(self.tTime.fig, self.outs[max(0, self.cmbTime.currentIndex())]); self.tTime.canvas.draw_idle()

    # ---- save / load ------------------------------------------------------------------------------
    def save_results(self):
        if not self.outs:
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save results', 'csd_results.pkl', 'Pickle (*.pkl)')
        if fn:
            with open(fn, 'wb') as f:
                pickle.dump(self.outs, f)

    def load_results(self):
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Load results', '', 'Pickle (*.pkl)')
        if fn:
            with open(fn, 'rb') as f:
                self.show_results(pickle.load(f))


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow(); w.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
