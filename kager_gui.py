#!/usr/bin/env python3
"""
kager_gui.py - single-neuron GUI for the Kager, Wadman & Somjen (2000) model.

Run:   python kager_gui.py          (conda env CSD_Sim)

  - Pick a paper protocol (Figs 3, 4, 5-7, 8, 9, 10) and press "Load preset", or set any
    parameter by hand. Soma / dendrite values are separate fields.
  - Run. The plot shows soma and dendrite Vm with ENa and EK, ion concentrations and
    currents, laid out like the paper's figures; the Summary tab compares the run
    with what the paper reports for that protocol.
  - The SCN5A group puts an SCN5A-type pool inside the somatic INa,T, with the same
    variant parameters as the network model.
Model code: kager_cell.py (its docstring lists every value the paper does not state).
"""
import sys, copy, time, traceback
import numpy as np
from PyQt5 import QtCore, QtWidgets
import matplotlib
matplotlib.rcParams.update({'font.size': 8})
from matplotlib.figure import Figure
try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar
except ImportError:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as Canvas, NavigationToolbar2QT as Toolbar
import kager_cell as kc
from kager_script import plot_cell, metrics, format_metrics

# (group, key, label, min, max, step, decimals)   key syntax: 'a', 'a[i]', 'a.b'
SPEC = [
    ('Stimulus (soma)', 'stimAmp', 'Current (nA)', -5, 10, 0.05, 3),
    ('Stimulus (soma)', 'stimStart', 'Start (ms)', 0, 1e5, 50, 0),
    ('Stimulus (soma)', 'stimDur', 'Duration (ms)', 0, 1e5, 50, 0),
    ('Stimulus (soma)', 'T', 'Simulated time (ms)', 100, 6e5, 1000, 0),
    ('Soma conductances (mS/cm2)', 'gNaT[0]', 'INa,T  (paper 1.0)', 0, 100, 0.1, 4),
    ('Soma conductances (mS/cm2)', 'gNaP[0]', 'INa,P  (paper 0.02)', 0, 10, 0.005, 4),
    ('Soma conductances (mS/cm2)', 'gKDR[0]', 'IK,DR  (paper 1.0)', 0, 100, 0.1, 4),
    ('Soma conductances (mS/cm2)', 'gKA[0]', 'IK,A  (paper 0.1)', 0, 100, 0.01, 4),
    ('Soma conductances (mS/cm2)', 'gNMDA[0]', 'INMDA  (paper: dendrites only)', 0, 10, 0.01, 4),
    ('Soma conductances (mS/cm2)', 'gFix[0]', 'Fixed leak, E = -70  (paper 0.2)', 0, 10, 0.01, 4),
    ('Dendrite conductances (mS/cm2)', 'gNaP[1]', 'INa,P  (paper 0.02)', 0, 10, 0.005, 4),
    ('Dendrite conductances (mS/cm2)', 'gKDR[1]', 'IK,DR  (paper 1.0)', 0, 100, 0.1, 4),
    ('Dendrite conductances (mS/cm2)', 'gKA[1]', 'IK,A  (paper 0.1)', 0, 100, 0.01, 4),
    ('Dendrite conductances (mS/cm2)', 'gNMDA[1]', 'INMDA  (paper 0.1 in SD runs)', 0, 10, 0.01, 4),
    ('Dendrite conductances (mS/cm2)', 'gFix[1]', 'Fixed leak  (not stated; 0)', 0, 10, 0.01, 4),
    ('Pump and glial buffer', 'Imax', 'Pump Imax (uA/cm2; paper 13)', 0, 200, 0.5, 2),
    ('Pump and glial buffer', 'pumpScale', 'Pump scale after balancing (Fig 4: 0.56)', 0, 5, 0.02, 2),
    ('Pump and glial buffer', 'KmK', 'Pump KmK (mM)', 0.1, 50, 0.1, 2),
    ('Pump and glial buffer', 'KmNa', 'Pump KmNa (mM)', 0.1, 100, 0.5, 2),
    ('Pump and glial buffer', 'Btot', 'Buffer total (mM; paper 500)', 0, 5000, 10, 1),
    ('Pump and glial buffer', 'kb1', 'Buffer k1 (1/ms)', 0, 1, 0.0001, 5),
    ('Pump and glial buffer', 'kb2', 'Buffer k2 max (1/(mM ms))', 0, 1, 0.0001, 5),
    ('Pump and glial buffer', 'Kth', 'Buffer midpoint (mM; paper 15)', 0, 100, 0.5, 2),
    ('Pump and glial buffer', 'Kslope', 'Buffer slope (mM; paper 1.09)', 0.01, 20, 0.01, 3),
    ('Cell, space, GHK', 'Rc', 'Soma-dendrite coupling (MOhm) [fitted]', 0.1, 1e4, 5, 1),
    ('Cell, space, GHK', 'ISVF', 'Interstitial / cell volume (paper 0.15)', 0.01, 2, 0.01, 3),
    ('Cell, space, GHK', 'ghkScale', 'GHK scale (1 = as printed)', 0.001, 10, 0.05, 3),
    ('Cell, space, GHK', 'Mg', '[Mg]o (mM)', 0, 10, 0.1, 2),
    ('Cell, space, GHK', 'Vrest', 'Resting Vm for leak balance (mV)', -100, -30, 1, 1),
    ('Resting concentrations (mM)', 'Ko0', '[K]o', 0.5, 50, 0.1, 2),
    ('Resting concentrations (mM)', 'Ki0', '[K]i', 10, 300, 0.5, 2),
    ('Resting concentrations (mM)', 'Nao0', '[Na]o', 10, 300, 0.5, 2),
    ('Resting concentrations (mM)', 'Nai0', '[Na]i', 1, 100, 0.5, 2),
    ('SCN5A pool in INa,T (soma)', 'scn5a', 'SCN5A share of gNa,T', 0, 1, 0.01, 3),
    ('SCN5A pool in INa,T (soma)', 'mutFrac', 'Mutant share of SCN5A pool', 0, 1, 0.05, 3),
    ('SCN5A pool in INa,T (soma)', 'nav15_dVact', 'Nav1.5 WT activation shift (mV)', -30, 30, 0.5, 2),
    ('SCN5A pool in INa,T (soma)', 'nav15_dVinact', 'Nav1.5 WT inactivation shift (mV)', -30, 30, 0.5, 2),
    ('SCN5A pool in INa,T (soma)', 'mut.peakScale', 'Mutant: peak current x', 0, 10, 0.05, 3),
    ('SCN5A pool in INa,T (soma)', 'mut.dVact', 'Mutant: activation shift (mV)', -30, 30, 0.5, 2),
    ('SCN5A pool in INa,T (soma)', 'mut.dVinact', 'Mutant: inactivation shift (mV)', -30, 30, 0.5, 2),
    ('SCN5A pool in INa,T (soma)', 'mut.tauInactScale', 'Mutant: inactivation tau x', 0.05, 20, 0.05, 3),
    ('SCN5A pool in INa,T (soma)', 'mut.lateFrac', 'Mutant: late current (fraction)', 0, 1, 0.005, 4),
    ('SCN5A pool in INa,T (soma)', 'mut.recScale', 'Mutant: recovery rate x', 0.05, 20, 0.05, 3),
    ('Numerics', 'dt', 'Time step (ms)', 0.001, 0.1, 0.005, 4),
    ('Numerics', 'tSettle', 'Settling before t = 0 (ms)', 0, 1e5, 500, 0),
    ('Numerics', 'recDt', 'Recording interval (ms)', 0.01, 100, 0.1, 3),
]
COMBOS = [('Cell, space, GHK', 'ghkMode', 'GHK units', ['physical', 'neuron']),
          ('Cell, space, GHK', 'leakMode', 'Na/K leaks', ['balance', 'paper'])]


def get_path(P, key):
    if '[' in key:
        n, i = key[:-1].split('['); return P[n][int(i)]
    if '.' in key:
        a, b = key.split('.'); return P[a][b]
    return P[key]


def set_path(P, key, val):
    if '[' in key:
        n, i = key[:-1].split('['); P[n] = np.array(P[n], float); P[n][int(i)] = val
    elif '.' in key:
        a, b = key.split('.'); P[a] = dict(P[a]); P[a][b] = val
    else:
        P[key] = val


class Worker(QtCore.QThread):
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, P):
        super().__init__(); self.P = P

    def run(self):
        try:
            self.done.emit(kc.run_cell(self.P))
        except Exception:
            self.failed.emit(traceback.format_exc())


class Main(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Kager, Wadman & Somjen 2000: single neuron')
        self.resize(1500, 950)
        self.w = {}; self.c = {}; self.o = None; self.preset = None
        left = QtWidgets.QWidget(); lv = QtWidgets.QVBoxLayout(left)
        pr = QtWidgets.QGroupBox('Paper protocol'); pl = QtWidgets.QVBoxLayout(pr)
        self.cmbPreset = QtWidgets.QComboBox(); self.cmbPreset.addItems(list(kc.PRESETS))
        self.lblPreset = QtWidgets.QLabel(); self.lblPreset.setWordWrap(True)
        self.cmbPreset.currentIndexChanged.connect(self.show_preset_text)
        b = QtWidgets.QPushButton('Load preset (defaults + protocol)'); b.clicked.connect(self.load_preset)
        pl.addWidget(self.cmbPreset); pl.addWidget(self.lblPreset); pl.addWidget(b); lv.addWidget(pr)
        groups = {}
        for g, key, label, lo, hi, step, dec in SPEC:
            if g not in groups:
                box = QtWidgets.QGroupBox(g); groups[g] = QtWidgets.QFormLayout(box); lv.addWidget(box)
            sp = QtWidgets.QDoubleSpinBox(); sp.setDecimals(dec); sp.setRange(lo, hi); sp.setSingleStep(step)
            sp.setKeyboardTracking(False); groups[g].addRow(label, sp); self.w[key] = sp
        for g, key, label, items in COMBOS:
            cb = QtWidgets.QComboBox(); cb.addItems(items); groups[g].addRow(label, cb); self.c[key] = cb
        lv.addStretch(1)
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(left); scroll.setWidgetResizable(True); scroll.setMinimumWidth(400)

        right = QtWidgets.QWidget(); rv = QtWidgets.QVBoxLayout(right)
        top = QtWidgets.QHBoxLayout()
        self.btnRun = QtWidgets.QPushButton('Run'); self.btnRun.clicked.connect(self.run)
        self.btnReset = QtWidgets.QPushButton('Reset to paper defaults'); self.btnReset.clicked.connect(self.reset)
        self.btnSave = QtWidgets.QPushButton('Save traces (.npz)...'); self.btnSave.clicked.connect(self.save)
        self.lbl = QtWidgets.QLabel('Ready. The first run compiles the model (~20 s).'); self.lbl.setWordWrap(True)
        for x in (self.btnRun, self.btnReset, self.btnSave):
            top.addWidget(x)
        top.addWidget(self.lbl, 1)
        rv.addLayout(top)
        self.tabs = QtWidgets.QTabWidget()
        self.fig = Figure(figsize=(13, 9), constrained_layout=True); self.canvas = Canvas(self.fig)
        pw = QtWidgets.QWidget(); pv = QtWidgets.QVBoxLayout(pw); pv.addWidget(Toolbar(self.canvas, pw)); pv.addWidget(self.canvas, 1)
        self.txt = QtWidgets.QPlainTextEdit(); self.txt.setReadOnly(True)
        self.txt.setStyleSheet('font-family: Consolas, monospace; font-size: 10pt;')
        self.tabs.addTab(pw, 'Traces'); self.tabs.addTab(self.txt, 'Summary')
        rv.addWidget(self.tabs, 1)
        split = QtWidgets.QSplitter(); split.addWidget(scroll); split.addWidget(right); split.setSizes([420, 1080])
        self.setCentralWidget(split)
        self.set_fields(kc.default_cell()); self.show_preset_text()

    # ---- fields -----------------------------------------------------------------
    def set_fields(self, P):
        for key, sp in self.w.items():
            sp.setValue(float(get_path(P, key)))
        for key, cb in self.c.items():
            cb.setCurrentText(P[key])

    def collect(self):
        P = kc.default_cell()
        for key, sp in self.w.items():
            set_path(P, key, sp.value())
        for key, cb in self.c.items():
            P[key] = cb.currentText()
        return P

    def show_preset_text(self):
        d, _, res = kc.PRESETS[self.cmbPreset.currentText()]
        self.lblPreset.setText(f'<b>Protocol:</b> {d}<br><b>Paper:</b> {res}')

    def load_preset(self):
        self.preset = self.cmbPreset.currentText()
        self.set_fields(kc.apply_preset(kc.default_cell(), self.preset))
        self.lbl.setText(f'Loaded "{self.preset}". Press Run.')

    def reset(self):
        self.preset = None; self.set_fields(kc.default_cell()); self.lbl.setText('Paper defaults loaded.')

    # ---- run -------------------------------------------------------------------------
    def run(self):
        P = self.collect()
        self.btnRun.setEnabled(False); self.lbl.setText('Running...'); self.t0 = time.time()
        self.worker = Worker(P); self.worker.done.connect(self.on_done); self.worker.failed.connect(self.on_fail)
        self.worker.start()

    def on_fail(self, msg):
        self.btnRun.setEnabled(True); self.lbl.setText(msg.strip().splitlines()[-1])
        QtWidgets.QMessageBox.critical(self, 'Run failed', msg)

    def on_done(self, o):
        self.o = o; self.btnRun.setEnabled(True)
        name = self.preset or 'custom parameters'
        plot_cell(self.fig, o, name); self.canvas.draw_idle()
        m = metrics(o)
        txt = [f'Run: {name}   ({time.time() - self.t0:.1f} s)', '']
        if self.preset:
            d, _, res = kc.PRESETS[self.preset]
            txt += [f'Protocol: {d}', f'Paper:    {res}', '']
        txt += ['Model:', format_metrics(m), '',
                f'Leaks used (mS/cm2, soma/dendrite): Na {o["gNaL"][0]:.4f}/{o["gNaL"][1]:.4f}, '
                f'K {o["gKL"][0]:.4f}/{o["gKL"][1]:.4f}   (paper prints 0.02 and 0.07; '
                f'leakMode "{o["P"]["leakMode"]}")',
                f'GHK: {o["P"]["ghkMode"]} x {o["P"]["ghkScale"]}',
                '', 'Values the paper does not state and how they were filled in: see kager_cell.py docstring.']
        self.txt.setPlainText('\n'.join(txt))
        self.lbl.setText(f'Done in {time.time() - self.t0:.1f} s. {m["spikes"]} spikes, peak [K]o '
                         f'{m["peak_Ko_soma"]:.1f} mM (soma), longest depolarisation {m["sd_duration"]:.1f} s.')

    def save(self):
        if self.o is None:
            return
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save traces', 'kager_run.npz', 'NumPy (*.npz)')
        if fn:
            np.savez(fn, **{k: v for k, v in self.o.items() if isinstance(v, np.ndarray)})


def main():
    app = QtWidgets.QApplication(sys.argv)
    m = Main(); m.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
