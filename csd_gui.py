#!/usr/bin/env python3
"""
csd_gui.py - Cortical spreading depression in 100 Hodgkin-Huxley point neurons
(5 layers; E, PV, SST, VIP) coupled through extracellular K+ on a 2D cortical
square, with an SCN5A-type Na+ channel pool whose properties can be altered.

Run:   python csd_gui.py
Needs: numpy, matplotlib, PyQt5, numba   (conda env CSD_Sim); model code is in csd_model.py

How to use
  1. Set parameters on the left (defaults: Pospischil / Kager values, see csd_model.py).
  2. Edit the variant table: each row is one simulation (Na-channel change).
     Row 1 = wild type, row 2 = peak Na current 0.5x on the SCN5A pool.
  3. Run. Results appear in the tabs on the right:
       Top-down   K+ field, excitatory and inhibitory Vm; slider / play
       Arrival    when [K+]o and each cell's depolarisation first arrives
       Time       layer-mean Vm, raster, local K+, wave-front fit
       Compare    front speed and recruitment across variants
  Each plot has the matplotlib toolbar (zoom, save PNG).

Model notes
  - Point neurons combining Pospischil 2008 (cell-type currents INa, IKd, IM, IT, IL,
    leak) with Kager 2000 (INa,P, IK,A, [K]o-gated INMDA, Na/K/fixed leaks balanced
    against the Na/K pump, [Na]i/[K]i per cell, [Na]o/[K]o on the 2D grid with
    interstitial volume 15% of cell volume, glial K+ buffer). Na+ and K+ diffuse on
    the grid. The csd_model.py docstring lists every source and every choice made
    where the two papers do not overlap.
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

from csd_model import (RTF, F, TYPES, LAYERS, Cancelled, default_params, run_model, calibrate_pumps,
                       run_job, pool_init, warmup, build_network)


RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def slug(s, n=60):
    """File-name-safe version of a label: 'Peak Na 0.5x (SCN5A pool)' -> 'Peak-Na-0.5x-SCN5A-pool'."""
    out = ''.join(ch if ch.isalnum() or ch in '.+-' else '-' for ch in str(s))
    while '--' in out:
        out = out.replace('--', '-')
    return out.strip('-')[:n] or 'run'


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

    def _calibrate(self):
        """Calibrate the pumps once, on the wild type (first row's network with no SCN5A change),
        and give every variant the same pumps, so variants differ only in the channel change."""
        P0 = copy.deepcopy(self.jobs[0][1])
        if float(P0.get('pumpCal', 0)) <= 0:
            return
        if any(P['seed'] != P0['seed'] or P['targetInDeg'] != P0['targetInDeg'] or P['connScale'] != P0['connScale']
               for _, P in self.jobs):
            return                                   # different networks: each run calibrates itself
        # other settings (SCN5A or setting columns) share the first row's pumps, so variants differ
        # only in the setting changed
        P0['mut'] = dict(peakScale=1., dVact=0., dVinact=0., tauInactScale=1., lateFrac=0., recScale=1.)
        P0['mutFrac'] = 0.0; P0['scn5aScale'] = 1.0
        self.progress.emit(0.0, 'Calibrating pumps under drive (once: first row, SCN5A at wild type)...')
        Ical = calibrate_pumps(P0)
        for _, P in self.jobs:
            P['_ImaxCal'] = Ical

    def run(self):
        try:
            self._calibrate()
            if self._cancel:
                raise Cancelled()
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


E_MARK = dict(ls='none', marker='o', ms=3.6, mfc='#ff70ff', mec='#5a005a', mew=0.5)   # E cells: light magenta,
I_MARK = dict(ls='none', marker='^', ms=4, mfc='c', mec='#004a4a', mew=0.4)          # dark rim (visible on black and white)


def draw_cell_markers(ax, net):
    isE = net['type'] == 0
    ax.plot(net['x'][isE], net['y'][isE], **E_MARK)
    ax.plot(net['x'][~isE], net['y'][~isE], **I_MARK)


def draw_k_stills(fig, o, times, front=True):
    """[K+]o field at the snapshots nearest to `times`, side by side, one shared colorbar."""
    ts = np.asarray(o['tSnap'], float); L = o['P']['L']; thr = o['P']['k']['thr']
    idx = [int(np.argmin(np.abs(ts - t))) for t in times]
    axs = np.atleast_1d(fig.subplots(1, len(idx), sharey=True))
    for j, (a, s) in enumerate(zip(axs, idx)):
        Kf = o['Ksnap'][s]
        im = a.imshow(Kf, origin='lower', extent=[0, L, 0, L], vmin=0, vmax=60, cmap='hot')
        draw_cell_markers(a, o['net'])
        if front and Kf.max() > thr > Kf.min():
            a.contour(o['xc'], o['xc'], Kf, levels=[thr], colors='w', linewidths=1.0, linestyles='--')
        a.set_title(f't = {ts[s]:.0f} s', fontsize=10)
        a.set_xlabel('x (mm)', fontsize=8); a.tick_params(labelsize=7)
        if j == 0:
            a.set_ylabel('y (mm)', fontsize=8)
    fig.colorbar(im, ax=list(axs), fraction=0.046 / max(1, len(idx)) ** 0.5, pad=0.02, label='[K$^+$]$_o$ (mM)')


class StillsDialog(QtWidgets.QDialog):
    def __init__(self, parent, tmin, tmax):
        super().__init__(parent)
        self.setWindowTitle('K+ stills')
        self.spnN = QtWidgets.QSpinBox(); self.spnN.setRange(2, 20); self.spnN.setValue(6)
        self.spnA = QtWidgets.QDoubleSpinBox(); self.spnB = QtWidgets.QDoubleSpinBox()
        for w, v in ((self.spnA, tmin), (self.spnB, tmax)):
            w.setRange(tmin, tmax); w.setDecimals(1); w.setSingleStep(5); w.setValue(v); w.setSuffix(' s')
            w.valueChanged.connect(self.update_info)
        self.spnN.valueChanged.connect(self.update_info)
        self.lbl = QtWidgets.QLabel()
        form = QtWidgets.QFormLayout(self)
        form.addRow('Number of stills (n)', self.spnN)
        form.addRow('First still at', self.spnA); form.addRow('Last still at', self.spnB)
        form.addRow(self.lbl)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); form.addRow(bb)
        self.update_info()

    def values(self):
        a, b = self.spnA.value(), self.spnB.value()
        return self.spnN.value(), min(a, b), max(a, b)

    def update_info(self):
        n, a, b = self.values()
        ts = np.linspace(a, b, n)
        self.lbl.setText(f'One still every {(b - a) / max(1, n - 1):.1f} s:\n' + ', '.join(f'{t:.0f}' for t in ts) + ' s')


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
        self.btnVideo = QtWidgets.QPushButton('Export video (mp4)')
        self.btnVideo.setToolTip('Render the variant shown here, every snapshot, to an mp4 file (needs ffmpeg)')
        self.btnVideo.clicked.connect(self.export_video)
        self.btnMovie = QtWidgets.QPushButton('Cinematic movie (mp4)')
        self.btnMovie.setToolTip('Reconstruct the variant shown here from the 10 ms data: neuron flashes on black,\n'
                                 'depolarised cells as embers, [K+]o haze (needs ffmpeg)')
        self.btnMovie.clicked.connect(self.export_movie)
        self.btnStills = QtWidgets.QPushButton('K+ stills (figure)')
        self.btnStills.setToolTip('Save n evenly spaced [K+]o panels of the variant shown here, side by side,\n'
                                  'as one figure for the paper (png, pdf or svg)')
        self.btnStills.clicked.connect(self.export_stills)
        bot.addWidget(self.btnPlay); bot.addWidget(self.slider, 1); bot.addWidget(self.lblT)
        bot.addWidget(self.btnStills); bot.addWidget(self.btnVideo); bot.addWidget(self.btnMovie)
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
        draw_cell_markers(a1, net)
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

    def export_video(self):
        if not self.outs or self.axes is None:
            QtWidgets.QMessageBox.information(self, 'Export video', 'No results to export yet.'); return
        from matplotlib import animation
        if not animation.writers.is_available('ffmpeg'):
            QtWidgets.QMessageBox.warning(self, 'Export video', 'ffmpeg was not found on the PATH.\n'
                                          'Install it (e.g. "winget install ffmpeg") and restart the GUI.'); return
        o = self.outs[max(0, self.cmbVar.currentIndex())]
        nfr = len(o['tSnap']); dts = float(o['tSnap'][1] - o['tSnap'][0]) if nfr > 1 else 0.5
        fps, ok = QtWidgets.QInputDialog.getInt(
            self, 'Export video', f'Frame rate (frames per second)\n{nfr} frames, one per {dts:g} s of simulation.\n'
            f'At 10 fps the video lasts {nfr / 10:.0f} s ({10 * dts:g} s simulated per second of video).', 10, 1, 120)
        if not ok:
            return
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default = os.path.join(RESULTS_DIR, f"{time.strftime('%Y-%m-%d_%H%M')}_topdown_{slug(o['label'])}_"
                                            f"{slug(self.cmbMet.currentText())}_{fps}fps.mp4")
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save video', default, 'MP4 video (*.mp4)')
        if not fn:
            return
        if self.btnPlay.isChecked():
            self.btnPlay.setChecked(False)
        s0 = self.slider.value()
        prog = QtWidgets.QProgressDialog('Rendering video...', 'Cancel', 0, nfr, self)
        prog.setWindowModality(QtCore.Qt.WindowModal); prog.setMinimumDuration(0)
        # the frame size follows the window; libx264 / yuv420p need even width and height, so pad
        # by at most one black pixel (matplotlib pads only when the codec is named 'h264')
        writer = animation.FFMpegWriter(fps=fps, codec='libx264',
                                        extra_args=['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p'])
        cancelled = False
        try:
            with writer.saving(self.fig, fn, dpi=110):
                for i in range(nfr):
                    if prog.wasCanceled():
                        cancelled = True; break
                    self.slider.setValue(i)                  # refresh() updates the figure
                    writer.grab_frame()
                    prog.setValue(i + 1); QtWidgets.QApplication.processEvents()
        except Exception as e:
            prog.close(); QtWidgets.QMessageBox.critical(self, 'Export video', f'Video export failed:\n{e}'); return
        finally:
            self.slider.setValue(s0)
        prog.close()
        if cancelled:
            try:
                os.remove(fn)
            except OSError:
                pass
            return
        QtWidgets.QMessageBox.information(self, 'Export video', f'Saved:\n{fn}')

    def export_stills(self):
        if not self.outs or self.axes is None:
            QtWidgets.QMessageBox.information(self, 'K+ stills', 'No results to export yet.'); return
        o = self.outs[max(0, self.cmbVar.currentIndex())]
        ts = np.asarray(o['tSnap'], float)
        dlg = StillsDialog(self, float(ts[0]), float(ts[-1]))
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        n, t0, t1 = dlg.values()
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default = os.path.join(RESULTS_DIR, f"{time.strftime('%Y-%m-%d_%H%M')}_K-stills_{slug(o['label'])}_{n}x.png")
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save stills', default,
                                                      'PNG (*.png);;PDF (*.pdf);;SVG (*.svg)')
        if not fn:
            return
        f = Figure(figsize=(2.3 * n + 1.0, 2.9), constrained_layout=True)
        draw_k_stills(f, o, np.linspace(t0, t1, n), self.chkFront.isChecked())
        f.savefig(fn, dpi=300)
        QtWidgets.QMessageBox.information(self, 'K+ stills', f'Saved:\n{fn}')

    def export_movie(self):
        if not self.outs:
            QtWidgets.QMessageBox.information(self, 'Cinematic movie', 'No results to export yet.'); return
        import csd_movie
        if not csd_movie.ffmpeg_path():
            QtWidgets.QMessageBox.warning(self, 'Cinematic movie', 'ffmpeg was not found on the PATH.\n'
                                          'Install it (e.g. "winget install ffmpeg") and restart the GUI.'); return
        o = self.outs[max(0, self.cmbVar.currentIndex())]
        dlg = MovieDialog(self, o)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        a = dlg.settings()
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default = os.path.join(RESULTS_DIR, f"{time.strftime('%Y-%m-%d_%H%M')}_movie_{slug(o['label'])}_"
                                            f"{a['step_bins'] * o['P']['recDt']:.0f}ms-per-frame_{a['fps']}fps.mp4")
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save movie', default, 'MP4 video (*.mp4)')
        if not fn:
            return
        if self.btnPlay.isChecked():
            self.btnPlay.setChecked(False)
        prog = QtWidgets.QProgressDialog('Rendering movie...', 'Cancel', 0, 1000, self)
        prog.setWindowModality(QtCore.Qt.WindowModal); prog.setMinimumDuration(0)

        def cb(frac):
            prog.setValue(int(frac * 1000)); QtWidgets.QApplication.processEvents()
            return prog.wasCanceled()
        try:
            done = csd_movie.render_movie(o, fn, progress=cb, **a)
        except Exception as e:
            prog.close(); QtWidgets.QMessageBox.critical(self, 'Cinematic movie', f'Movie export failed:\n{e}'); return
        prog.close()
        if done:
            QtWidgets.QMessageBox.information(self, 'Cinematic movie', f'Saved:\n{fn}')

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


class MovieDialog(QtWidgets.QDialog):
    """Settings for the cinematic movie (csd_movie.render_movie)."""
    def __init__(self, parent, o):
        super().__init__(parent)
        self.o = o
        self.setWindowTitle(f"Cinematic movie: {o['label']}")
        dtms = o['P']['recDt']; Tend = o['spk'].shape[1] * dtms / 1000
        form = QtWidgets.QFormLayout(self)
        form.addRow(QtWidgets.QLabel(f'Reconstructed from the stored {dtms:g} ms data (spikes per bin, Vm) and the '
                                     f'[K+]o snapshots. Run length {Tend:g} s.'))
        self.spnFps = QtWidgets.QSpinBox(); self.spnFps.setRange(1, 120); self.spnFps.setValue(30)
        self.spnStep = QtWidgets.QSpinBox(); self.spnStep.setRange(int(dtms), 5000); self.spnStep.setSingleStep(int(dtms))
        self.spnStep.setValue(int(5 * dtms)); self.spnStep.setSuffix(' ms')
        self.spnStep.setToolTip(f'Simulated time per frame (multiple of {dtms:g} ms). Spikes in between are all shown.')
        self.spnT0 = QtWidgets.QDoubleSpinBox(); self.spnT1 = QtWidgets.QDoubleSpinBox()
        for w, v in ((self.spnT0, 0.0), (self.spnT1, Tend)):
            w.setRange(0, Tend); w.setDecimals(2); w.setSuffix(' s'); w.setValue(v)
        self.cmbRes = QtWidgets.QComboBox(); self.cmbRes.addItems(['720', '1080', '1440']); self.cmbRes.setCurrentText('1080')
        self.chkK = QtWidgets.QCheckBox('[K+]o haze'); self.chkK.setChecked(True)
        self.chkD = QtWidgets.QCheckBox('Embers on depolarised cells (Vm > -40 mV)'); self.chkD.setChecked(True)
        self.spnW = QtWidgets.QSpinBox(); self.spnW.setRange(1, max(1, os.cpu_count() or 1))
        self.spnW.setValue(max(1, min(16, (os.cpu_count() or 2) - 2)))
        self.spnW.setToolTip('Frames are drawn in parallel by this many processes (1 = in the GUI process).')
        self.chkGpu = QtWidgets.QCheckBox('Encode on the GPU (NVIDIA NVENC; falls back to CPU if unavailable)')
        self.chkGpu.setChecked(True)
        form.addRow('Frame rate (fps)', self.spnFps); form.addRow('Simulated time per frame', self.spnStep)
        form.addRow('From', self.spnT0); form.addRow('To', self.spnT1)
        form.addRow('Height (pixels)', self.cmbRes); form.addRow(self.chkK); form.addRow(self.chkD)
        form.addRow('Drawing processes', self.spnW); form.addRow(self.chkGpu)
        self.lblEst = QtWidgets.QLabel(); form.addRow(self.lblEst)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText('Render')
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject); form.addRow(bb)
        for w in (self.spnFps, self.spnStep, self.spnT0, self.spnT1):
            w.valueChanged.connect(self.update_est)
        self.update_est()

    def settings(self):
        dtms = self.o['P']['recDt']
        return dict(fps=self.spnFps.value(), step_bins=max(1, int(round(self.spnStep.value() / dtms))),
                    t0=self.spnT0.value(), t1=max(self.spnT0.value() + 0.01, self.spnT1.value()),
                    size=int(self.cmbRes.currentText()), show_k=self.chkK.isChecked(), show_depol=self.chkD.isChecked(),
                    workers=self.spnW.value(), gpu=self.chkGpu.isChecked())

    def update_est(self, *args):
        import csd_movie
        a = self.settings()
        nfr, dur = csd_movie.estimate(self.o, a['fps'], a['step_bins'], a['t0'], a['t1'])
        sim_per_s = a['step_bins'] * self.o['P']['recDt'] / 1000 * a['fps']
        self.lblEst.setText(f'{nfr} frames -> {dur:.0f} s of video ({sim_per_s:g} s simulated per second of video)')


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
    a2.set_xlabel('time (s)'); a2.set_ylabel('distance from perturbation (mm)'); a2.set_title('Front position')
    if a2.get_legend_handles_labels()[0]:
        a2.legend(fontsize=8)
    a3.set_xlabel('depolarisation onset (s)'); a3.set_ylabel('fraction of excitatory cells'); a3.set_title('Recruitment of excitatory cells'); a3.legend(fontsize=8)


def _variant_colors(n):
    """C0..C9 for up to 10 variants, tab20 beyond that, so colours do not repeat as fast."""
    if n <= 10:
        return [f'C{i}' for i in range(n)]
    cm = matplotlib.colormaps['tab20']
    return [cm(i % 20) for i in range(n)]


def compare_wide_size(n):
    """Figure size (in) for draw_compare_wide: about 1 in of bar-plot width per variant."""
    return max(14.0, 1.05 * n + 3.0), 11.0


def draw_compare_wide(fig, outs):
    """Uncluttered Compare view: full-width, widely spaced bar plot on top, the two line plots
    below, and one shared legend in its own panel instead of on the figures."""
    from matplotlib.lines import Line2D
    fig.clf()
    n = len(outs); cols = _variant_colors(n); names = [o['label'] for o in outs]
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1, 1, 0.6])
    a1 = fig.add_subplot(gs[0, :]); a2 = fig.add_subplot(gs[1, 0]); a3 = fig.add_subplot(gs[1, 1])
    aL = fig.add_subplot(gs[1, 2]); aL.axis('off')
    sp = [o['speed'] if np.isfinite(o['speed']) else 0 for o in outs]
    x = np.arange(n) * 1.8                                   # bar spacing 1.8, bar width 0.6
    bars = a1.bar(x, sp, width=0.6, color=cols, edgecolor='k', linewidth=0.5)
    a1.set_xticks(x); a1.set_xticklabels(names, rotation=40, ha='right', rotation_mode='anchor', fontsize=9)
    a1.set_xlim(x[0] - 1.2, x[-1] + 1.2)
    a1.set_ylabel('CSD front speed (mm/min)'); a1.set_title('Front speed')
    a1.grid(axis='y', alpha=0.3)
    for b, v in zip(bars, sp):
        a1.text(b.get_x() + b.get_width() / 2, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    for o, c in zip(outs, cols):
        if o['frontR'].size >= 10:
            bins = np.linspace(o['P']['k']['trigR'] + 0.1, o['frontR'].max(), 25)
            idx = np.digitize(o['frontR'], bins)
            xs = [o['frontT'][idx == j].mean() for j in range(1, len(bins)) if (idx == j).any()]
            ys = [0.5 * (bins[j - 1] + bins[j]) for j in range(1, len(bins)) if (idx == j).any()]
            a2.plot(xs, ys, lw=1.8, color=c)
        E = o['net']['type'] == 0
        on = np.sort(o['onset'][E & ~np.isnan(o['onset'])])
        a3.plot(on, np.arange(1, on.size + 1) / E.sum(), lw=1.8, color=c)
    a2.set_xlabel('time (s)'); a2.set_ylabel('distance from perturbation (mm)'); a2.set_title('Front position')
    a3.set_xlabel('depolarisation onset (s)'); a3.set_ylabel('fraction of excitatory cells'); a3.set_title('Recruitment of excitatory cells')
    handles = [Line2D([], [], color=c, lw=3) for c in cols]
    aL.legend(handles, names, loc='upper left', fontsize=8, frameon=False,
              ncol=1 if n <= 18 else 2, title='Variants', title_fontsize=9, borderaxespad=0)


class CompareWindow(QtWidgets.QMainWindow):
    """Separate window holding draw_compare_wide; scrolls sideways when there are many variants."""
    def __init__(self, parent, outs):
        super().__init__(parent)
        self.setWindowTitle(f'Compare - {len(outs)} variants')
        w, h = compare_wide_size(len(outs))
        self.tab = PlotTab(figsize=(w, h))
        self.tab.canvas.setMinimumWidth(int(w * 100)); self.tab.set_min_height(h * 80)
        draw_compare_wide(self.tab.fig, outs); self.tab.canvas.draw_idle()
        btn = QtWidgets.QPushButton('Save PNG...'); btn.clicked.connect(self.save)
        self.tab.layout().insertWidget(0, btn)
        self.setCentralWidget(self.tab)
        self.resize(1400, 950)

    def save(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save figure', os.path.join(RESULTS_DIR, 'compare_wide.png'), 'PNG (*.png)')
        if fn:
            self.tab.fig.savefig(fn, dpi=150)


TYPE_COLORS = ['#555555', '#2ca02c', '#ff7f0e', '#9467bd']           # E, PV, SST, VIP
TYPE_MARK = ['^', 'o', 'o', 'o']                                    # pyramidal = triangle
EXC_COL, INH_COL = '#d62728', '#1f77b4'


def draw_wiring(fig, P, label=''):
    """Wiring diagram of the network run_model will build for P (same seed, same rng order)."""
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.lines import Line2D
    from matplotlib.colors import TwoSlopeNorm
    net = build_network(P, np.random.default_rng(int(P['seed'])))
    N = net['N']; ty = net['type']; ly = net['layer']; x, y, z = net['x'], net['y'], net['z']
    W = net['WE'] - net['WI']                                       # signed conductance [post, pre], mS/cm2
    post, pre = np.nonzero(net['A'])
    wabs = np.abs(W[post, pre]); wmax = max(wabs.max() if wabs.size else 1.0, 1e-12)
    fig.clf()
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.75], height_ratios=[1.15, 1])
    aS = fig.add_subplot(gs[0, 0]); aT = fig.add_subplot(gs[0, 1]); aK = fig.add_subplot(gs[0, 2]); aK.axis('off')
    aM = fig.add_subplot(gs[1, 0]); aC = fig.add_subplot(gs[1, 1]); aX = fig.add_subplot(gs[1, 2]); aX.axis('off')
    # ---- anatomical views: side (x vs depth) and top (x vs y) -----------------------------------
    edges = np.concatenate([[0], np.cumsum(P['layerFrac'])]) * P['thick']
    for l in range(5):
        aS.axhspan(edges[l], edges[l + 1], color='0.93' if l % 2 == 0 else 'white', zorder=0)
        aS.text(P['L'] * 1.01, 0.5 * (edges[l] + edges[l + 1]), LAYERS[l], va='center', fontsize=8)
    order = np.argsort(-wabs)[::-1]                                  # strongest drawn last (on top)
    for ax, (u, v) in ((aS, (x, z)), (aT, (x, y))):
        for k in order:
            i, j = post[k], pre[k]
            ex = ty[j] == 0
            ax.add_patch(FancyArrowPatch((u[j], v[j]), (u[i], v[i]), arrowstyle='-|>', mutation_scale=7,
                                         lw=0.3 + 2.2 * wabs[k] / wmax, color=EXC_COL if ex else INH_COL,
                                         alpha=0.35, shrinkA=3, shrinkB=4, zorder=1))
        for t in range(4):
            m = ty == t
            ax.scatter(u[m], v[m], s=34, marker=TYPE_MARK[t], c=TYPE_COLORS[t], edgecolors='k', linewidths=0.4, zorder=3)
        ax.set_xlim(-0.05, P['L'] + 0.05); ax.set_xlabel('x (mm)')
    drv = (np.asarray(P['inLayerW'])[ly] * np.asarray(P['inTypeW'])[ty] > 0) & (P['inp']['rate'] > 0)
    for ax, v in ((aS, z), (aT, y)):
        ax.scatter(x[drv], v[drv], s=110, facecolors='none', edgecolors='gold', linewidths=1.4, zorder=2)
    aS.set_ylim(P['thick'], 0); aS.set_ylabel('depth from pia (mm)'); aS.set_title('Side view (all layers projected)')
    aT.set_ylim(-0.05, P['L'] + 0.05); aT.set_aspect('equal'); aT.set_ylabel('y (mm)'); aT.set_title('Top view (sheet)')
    # ---- legend panel -----------------------------------------------------------------------------
    h = [Line2D([], [], ls='none', marker=TYPE_MARK[t], mfc=TYPE_COLORS[t], mec='k', ms=7, label=TYPES[t]) for t in range(4)]
    h += [Line2D([], [], ls='none', marker='o', mfc='none', mec='gold', mew=1.4, ms=10, label='receives Poisson drive'),
          Line2D([], [], color=EXC_COL, lw=2, label='excitatory synapse (AMPA, from E)'),
          Line2D([], [], color=INH_COL, lw=2, label='inhibitory synapse (GABA-A, from PV/SST/VIP)')]
    wv = {'E\u2192E': P['wEE'], 'E\u2192I': P['wEI'], 'I\u2192E': P['wIE'], 'I\u2192I': P['wII']}
    h += [Line2D([], [], color='0.3', lw=0.3 + 2.2 * w / wmax, label=f'{k} {w * 1e3:.1f} \u00b5S/cm\u00b2') for k, w in wv.items()]
    aK.legend(handles=h, loc='upper left', fontsize=8, frameon=False, title='Arrow: pre \u2192 post; width \u221d conductance', title_fontsize=8)
    # ---- cell x cell signed matrix, sorted by layer then type -------------------------------------
    srt = np.lexsort((ty, ly))
    Ws = W[np.ix_(srt, srt)] * 1e3
    lim = max(np.abs(Ws).max(), 1e-9)
    im = aM.imshow(np.where(Ws == 0, np.nan, Ws), cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim), interpolation='nearest')
    aM.set_facecolor('0.97')
    bl = np.flatnonzero(np.diff(ly[srt])) + 0.5
    for b in bl:
        aM.axhline(b, color='k', lw=0.5); aM.axvline(b, color='k', lw=0.5)
    mids = [np.mean(np.flatnonzero(ly[srt] == l)) for l in range(5) if (ly == l).any()]
    labs = [LAYERS[l] for l in range(5) if (ly == l).any()]
    aM.set_xticks(mids); aM.set_xticklabels(labs, fontsize=7); aM.set_yticks(mids); aM.set_yticklabels(labs, fontsize=7)
    aM.set_xlabel('presynaptic cell (by layer, then E/PV/SST/VIP)'); aM.set_ylabel('postsynaptic cell')
    aM.set_title('Each synapse: red excitatory, blue inhibitory')
    fig.colorbar(im, ax=aM, fraction=0.046, pad=0.02, label='signed conductance (\u00b5S/cm\u00b2)')
    # ---- type x type summary -------------------------------------------------------------------------
    cnt = np.zeros((4, 4)); tot = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            blk = np.ix_(ty == b, ty == a)                          # post b, pre a
            cnt[a, b] = net['A'][blk].sum(); tot[a, b] = W[blk].sum() * 1e3
    lim2 = max(np.abs(tot).max(), 1e-9)
    im2 = aC.imshow(tot, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim2, lim2))
    for a in range(4):
        for b in range(4):
            aC.text(b, a, f'{int(cnt[a, b])}\n{tot[a, b]:+.0f}', ha='center', va='center', fontsize=8)
    aC.set_xticks(range(4)); aC.set_xticklabels(TYPES); aC.set_yticks(range(4)); aC.set_yticklabels(TYPES)
    aC.set_xlabel('postsynaptic type'); aC.set_ylabel('presynaptic type')
    aC.set_title('Synapse count / summed conductance (\u00b5S/cm\u00b2)')
    fig.colorbar(im2, ax=aC, fraction=0.046, pad=0.02)
    nE = int(net['A'][:, ty == 0].sum()); nI = int(net['A'].sum()) - nE
    txt = (f"{label}\nseed {P['seed']}, {N} cells ({', '.join(f'{TYPES[t]} {np.sum(ty == t)}' for t in range(4))})\n"
           f"{int(net['A'].sum())} synapses: {nE} excitatory, {nI} inhibitory\n"
           f"mean in-degree {net['A'].sum(1).mean():.1f} (target {P['targetInDeg']:g})\n\n"
           f"Strength: fixed per class pair (4 values above);\nno per-synapse variability.\n"
           f"Short-term depression U: E {P['Udep'][0]:g}, I {P['Udep'][1]:g}\n(tauRec {P['tauRec']:g} ms), changes it in time.\n"
           f"Not shown: K+/Na+ coupling through the\nextracellular grid (sigma {P['k']['sigma']:g} mm).")
    aX.text(0, 1, txt, va='top', fontsize=8, family='monospace', transform=aX.transAxes)
    fig.suptitle('Network wiring at initialization (before simulation)', fontsize=11)


class WiringWindow(QtWidgets.QMainWindow):
    def __init__(self, parent, P, label):
        super().__init__(parent)
        self.setWindowTitle(f'Wiring diagram - {label}')
        self.tab = PlotTab(figsize=(17, 11)); self.tab.set_min_height(1000); self.tab.canvas.setMinimumWidth(1500)
        draw_wiring(self.tab.fig, P, label); self.tab.canvas.draw_idle()
        btn = QtWidgets.QPushButton('Save figure...'); btn.clicked.connect(self.save)
        self.tab.layout().insertWidget(0, btn)
        self.setCentralWidget(self.tab); self.resize(1500, 1000); self.label = label

    def save(self):
        fn, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save figure', os.path.join(RESULTS_DIR, f'wiring_{slug(self.label)}.png'),
                                                      'PNG (*.png);;PDF (*.pdf);;SVG (*.svg)')
        if fn:
            self.tab.fig.savefig(fn, dpi=300)


def draw_sweep(fig, trio, key):
    """Wild type vs the down and up rows of one SCN5A parameter."""
    fig.clf()
    roles = [o['P'].get('_sweep', ('', ''))[1] for o in trio]
    if len(trio) < 2:
        fig.text(0.5, 0.5, 'No SCN5A sweep results for this parameter.\nUse "Run SCN5A sweep".',
                 ha='center', va='center', fontsize=11)
        return
    axs = fig.subplots(2, 3)
    a1, a2, a3 = axs[0]; a4, a5, a6 = axs[1]
    cols = [SWEEP_COLORS.get(r, 'C2') for r in roles]
    sp = [o['speed'] if np.isfinite(o['speed']) else 0 for o in trio]
    bars = a1.bar(range(len(trio)), sp, color=cols)
    a1.set_xticks(range(len(trio))); a1.set_xticklabels([o['label'] for o in trio], rotation=15, ha='right', fontsize=8)
    a1.set_ylabel('front speed (mm/min)'); a1.set_title('Front speed')
    for b, v in zip(bars, sp):
        a1.text(b.get_x() + b.get_width() / 2, v, f'{v:.2f}', ha='center', va='bottom', fontsize=8)
    for o, c in zip(trio, cols):
        lw = 2.2 if c == 'k' else 1.6
        if o['frontR'].size >= 10:
            bins = np.linspace(o['P']['k']['trigR'] + 0.1, o['frontR'].max(), 25)
            idx = np.digitize(o['frontR'], bins)
            xs = [o['frontT'][idx == j].mean() for j in range(1, len(bins)) if (idx == j).any()]
            ys = [0.5 * (bins[j - 1] + bins[j]) for j in range(1, len(bins)) if (idx == j).any()]
            a2.plot(xs, ys, lw=lw, color=c, label=o['label'])
        E = o['net']['type'] == 0
        on = np.sort(o['onset'][E & ~np.isnan(o['onset'])])
        a3.plot(on, np.arange(1, on.size + 1) / E.sum(), lw=lw, color=c, label=o['label'])
        a4.plot(o['t'], o['Ko'][E].mean(0), lw=lw, color=c, label=o['label'])
        nb = max(1, int(round(1000 / o['P']['recDt'])))                   # 1 s bins
        nw = o['spk'].shape[1] // nb
        r = o['spk'][E][:, :nw * nb].reshape(E.sum(), nw, nb).sum(2).mean(0)
        a5.plot(np.arange(1, nw + 1), r, lw=lw, color=c, label=o['label'])
        if 'Nai' in o:
            a6.plot(o['t'], o['Nai'][E].mean(0), lw=lw, color=c, label=o['label'])
    a2.set_xlabel('time (s)'); a2.set_ylabel('distance from disc (mm)'); a2.set_title('Front position')
    a3.set_xlabel('depolarisation onset (s)'); a3.set_ylabel('fraction of E cells'); a3.set_title('Recruitment of E cells')
    a4.set_xlabel('time (s)'); a4.set_ylabel('[K$^+$]$_o$ at E cells (mM)'); a4.set_title('Mean extracellular K$^+$')
    a5.set_xlabel('time (s)'); a5.set_ylabel('E firing rate (Hz)'); a5.set_title('Mean E firing rate (1 s bins)')
    a6.set_xlabel('time (s)'); a6.set_ylabel('[Na$^+$]$_i$ in E cells (mM)'); a6.set_title('Mean intracellular Na$^+$')
    for a in (a2, a3, a4, a5, a6):
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    fig.suptitle(f"SCN5A sweep: {dict((c[0], c[1]) for c in VCOLS)[key]}  (black wild type, blue down, red up)", fontsize=10)


# =============================================================================
#  MAIN WINDOW
# =============================================================================
# (group, key, label, kind, min, max, step, decimals)   key syntax: 'a', 'a.b', 'a[i]'
SPEC = [
    ('Simulation', 'T', 'Duration (s)', 'f', 5, 2000, 10, 0),
    ('Simulation', 'seed', 'Random seed', 'i', 0, 9999, 1, 0),
    ('Simulation', 'snapDt', 'Snapshot every (ms)', 'f', 100, 5000, 100, 0),
    ('CSD trigger (in the disc)', 'k.stim', 'Type: -1 none (control), 0 bolus, 1 KCl hold, 2 current, 3 pump block', 'i', -1, 3, 1, 0),
    ('CSD trigger (in the disc)', 'k.bolus', '[K+]o for bolus / KCl hold (mM)', 'f', 5, 150, 5, 1),
    ('CSD trigger (in the disc)', 'k.stimI', 'Current into disc neurons (nA)', 'f', -5, 10, 0.1, 2),
    ('CSD trigger (in the disc)', 'k.stimDur', 'Duration for types 1-3 (s)', 'f', 0, 200, 0.5, 1),
    ('CSD trigger (in the disc)', 'k.stimT0', 'Onset (s after start)', 'f', 0, 200, 1, 1),
    ('CSD trigger (in the disc)', 'k.trigR', 'Disc radius (mm)', 'f', 0.05, 1.0, 0.05, 2),
    ('CSD trigger (in the disc)', 'k.trigX', 'Disc centre x (mm)', 'f', 0, 2, 0.1, 2),
    ('CSD trigger (in the disc)', 'k.trigY', 'Disc centre y (mm)', 'f', 0, 2, 0.1, 2),
    ('Extracellular space and glia (Kager)', 'ISVF', 'ECS / cell volume (Kager 0.15)', 'f', 0.02, 2, 0.01, 3),
    ('Extracellular space and glia (Kager)', 'SVi', 'Cell surface / volume (1/um; Kager soma 0.734, whole cell 3.64)', 'f', 0.05, 20, 0.1, 3),
    ('Extracellular space and glia (Kager)', 'k.Btot', 'Fast buffer total (mM; Kager 500, default 5)', 'f', 0, 5000, 1, 1),
    ('Extracellular space and glia (Kager)', 'k.Kth', 'Buffer midpoint [K+]o (mM; Kager 15)', 'f', 1, 60, 0.5, 2),
    ('Extracellular space and glia (Kager)', 'k.D', 'K+ diffusion (mm2/ms)', 'f', 0, 1e-5, 1e-7, 9),
    ('Extracellular space and glia (Kager)', 'k.DNa', 'Na+ diffusion (mm2/ms)', 'f', 0, 1e-5, 1e-7, 9),
    ('Extra K+ clearance - NOT in Kager/Pospischil (0 = off)', 'k.Vup', 'Delayed glial uptake max (mM/s)', 'f', 0, 100, 0.5, 2),
    ('Extra K+ clearance - NOT in Kager/Pospischil (0 = off)', 'k.Kmup', 'Uptake half-max excess [K+]o (mM)', 'f', 0.5, 100, 0.5, 1),
    ('Extra K+ clearance - NOT in Kager/Pospischil (0 = off)', 'k.upHill', 'Uptake Hill exponent (1 damps near rest; 2 previous)', 'f', 1, 4, 1, 0),
    ('Extra K+ clearance - NOT in Kager/Pospischil (0 = off)', 'k.tauRet', 'Glial return time constant (s; 0 = never)', 'f', 0, 1000, 1, 1),
    ('Extra K+ clearance - NOT in Kager/Pospischil (0 = off)', 'k.tauBath', 'Bath/vascular time constant (s)', 'f', 0, 1000, 1, 1),
    ('Extracellular space and glia (Kager)', 'k.openEdge', 'Edges: 1 open to bath, 0 no-flux', 'i', 0, 1, 1, 0),
    ('Extracellular space and glia (Kager)', 'k.sigma', 'Release kernel width (mm)', 'f', 0.05, 1.0, 0.05, 2),
    ('Extracellular space and glia (Kager)', 'k.thr', 'Front threshold (mM)', 'f', 5, 40, 1, 1),
    ('Leak, pump, driving force (Kager)', 'pumpScale', 'Pump rate x (after balancing at rest)', 'f', 0, 10, 0.05, 2),
    ('Leak, pump, driving force (Kager)', 'ghk', 'GHK driving force (1) or Nernst (0)', 'i', 0, 1, 1, 0),
    ('Leak, pump, driving force (Kager)', 'pumpCal', 'Pump calibration under drive, s per pass (0 = off) [G]', 'f', 0, 120, 5, 1),
    ('INa,T slow inactivation - NOT in Kager/Pospischil', 'naSlow.tau', 'Time constant (ms; 0 = off)', 'f', 0, 200000, 1000, 0),
    ('INa,T slow inactivation - NOT in Kager/Pospischil', 'naSlow.V12', 'Half-inactivation V (mV)', 'f', -90, 0, 1, 1),
    ('INa,T slow inactivation - NOT in Kager/Pospischil', 'naSlow.k', 'Slope (mV)', 'f', 1, 20, 0.5, 1),
    ('KCC2 and glial K+ supply - NOT in Kager/Pospischil', 'kcc2', 'GABA-A Cl- out with K+ via KCC2: 1 on, 0 off', 'i', 0, 1, 1, 0),
    ('KCC2 and glial K+ supply - NOT in Kager/Pospischil', 'k.Vrel', 'Glial K+ release below rest [K+]o, max (mM/s; 0 = off)', 'f', 0, 100, 0.1, 2),
    ('Leak, pump, driving force (Kager)', 'Mg', '[Mg2+]o for NMDA block (mM)', 'f', 0, 10, 0.1, 2),
    ('Poisson input (per target cell)', 'inp.rate', 'Rate (Hz)', 'f', 0, 50000, 100, 0),
    ('Poisson input (per target cell)', 'inp.w', 'Event conductance (nS)', 'f', 0, 50, 0.1, 2),
    ('Poisson input (per target cell)', 'inp.tau', 'Decay tau (ms)', 'f', 0.5, 50, 0.5, 1),
    ('Poisson input (per target cell)', 'inp.dc', 'DC current (nA)', 'f', -2, 2, 0.01, 3),
    ('Poisson input (per target cell)', 'inp.start', 'Start (s)', 'f', 0, 1000, 1, 1),
    ('Poisson input (per target cell)', 'inp.stop', 'Stop (s)', 'f', 0, 10000, 10, 1),
    ('Poisson input (per target cell)', 'rampT', 'Ramp-in of input and background (s)', 'f', 0, 600, 5, 1),
    ('Network', 'targetInDeg', 'Target in-degree', 'f', 1, 40, 1, 1),
    ('Network', 'connScale', 'Range multiplier', 'f', 1, 20, 0.5, 1),
    ('Network', 'bgRate', 'Background drive (Hz)', 'f', 0, 3000, 50, 0),
    ('Network', 'thick', 'Cortical thickness (mm)', 'f', 1, 5, 0.1, 2),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[0]', 'E', 'f', 0, 1, 0.0005, 4),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[1]', 'PV', 'f', 0, 1, 0.0005, 4),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[2]', 'SST', 'f', 0, 1, 0.0005, 4),
    ('SCN5A-type share of gNa (HPA)', 'scn5aFrac[3]', 'VIP', 'f', 0, 1, 0.0005, 4),
]
SPEC_BY_KEY = {s[1]: s for s in SPEC}            # for setting columns in the variant table
T4 = '(E,PV,SST,VIP)'
LISTS = [('Poisson input (per target cell)', 'inLayerW', 'Layer weights (L1/2,L3,L4,L5,L6)', float, 5),
         ('Poisson input (per target cell)', 'inTypeW', 'Type weights ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'cellD', 'Diameter um, L = d ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'gleak', 'gleak mS/cm2 ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'Eleak', 'Eleak mV ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'gNa', 'gNa mS/cm2 ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'VT', 'VT mV ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'gKd', 'gKd mS/cm2 ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'gM', 'gM mS/cm2 ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'tauMax', 'IM tau max ms ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'gT', 'gT mS/cm2 ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'Vx', 'IT shift Vx mV ' + T4, float, 4),
         ('Cell types (Pospischil 2008)', 'gL', 'gL mS/cm2 ' + T4, float, 4),
         ('Kager currents (mS/cm2)', 'gNaP', 'INa,P ' + T4, float, 4),
         ('Kager currents (mS/cm2)', 'gKA', 'IK,A ' + T4, float, 4),
         ('Kager currents (mS/cm2)', 'gNMDA', 'INMDA, [K]o-gated ' + T4, float, 4),
         ('Leak, pump, driving force (Kager)', 'fixFrac', 'Fixed-leak share of gleak (Kager 0.69) ' + T4, float, 4),
         ('Layers', 'layerN', 'Neurons per layer (L1/2,L3,L4,L5,L6)', int, 5),
         ('Layers', 'scn5aLayerW', 'SCN5A layer weights', float, 5)]
VCOLS = [('name', 'Variant'), ('peakScale', 'Peak current x'), ('mutFrac', 'Altered share of SCN5A pool'),
         ('scn5aScale', 'SCN5A share x'), ('dVact', 'Activation shift (mV)'), ('dVinact', 'Inactivation shift (mV)'),
         ('tauInactScale', 'Inactivation tau x'), ('lateFrac', 'Late current'), ('recScale', 'Recovery rate x')]
VDEFAULT = [['Wild type', 1, 0, 1, 0, 0, 1, 0, 1],
            ['Peak Na 0.5x (SCN5A pool)', 0.5, 1, 1, 0, 0, 1, 0, 1]]

# SCN5A sweep (button 'Run SCN5A sweep'): wild type plus, for each of the 8 parameters, one
# row 'down' and one 'up'. (key, down value, up value, label format). Parameters that are
# 0 in the wild type get absolute values; 'mutFrac' rows carry the mutation in the variant
# table's second row (default: peak 0.5x), since the altered share alone changes nothing.
# Rows that alter the mutant pool (peakScale, dV*, tauInactScale, lateFrac, recScale) use mutFrac 1.
SWEEP = [('peakScale', 0.5, 1.5, 'x{:g}'),
         ('mutFrac', 0.5, 1.0, '{:g}'),
         ('scn5aScale', 0.5, 1.5, 'x{:g}'),
         ('dVact', -5.0, 5.0, '{:+g} mV'),
         ('dVinact', -5.0, 5.0, '{:+g} mV'),
         ('tauInactScale', 0.5, 1.5, 'x{:g}'),
         ('lateFrac', 0.005, 0.015, '{:.1%}'),
         ('recScale', 0.5, 1.5, 'x{:g}')]
SWEEP_COLORS = {'WT': 'k', 'down': 'C0', 'up': 'C3'}
# Typical range of each SCN5A parameter in disease variants (shown in the variant-table headers).
# Approximate, from general SCN5A channelopathy literature (Brugada loss of function, LQT3 gain
# of function); not checked against specific papers - treat as a guide, not data.
VRANGE = {'peakScale': '0-1.5; LoF to ~0',
          'mutFrac': '0-1; 0.5 = heterozygous',
          'scn5aScale': '0-7; HPA cluster max ~7x',
          'dVact': '-10 to +10',
          'dVinact': '-15 to +10',
          'tauInactScale': '0.5-3',
          'lateFrac': '0-0.03; WT <0.001',
          'recScale': '0.3-2'}


def sweep_rows(table_rows):
    """Variant rows for the SCN5A sweep: [(name, values by VCOLS order, (key, role))]."""
    keys = [c[0] for c in VCOLS]
    wt = dict(zip(keys, VDEFAULT[0]))
    ref = dict(zip(keys, table_rows[1])) if len(table_rows) > 1 else dict(wt, peakScale=0.5, mutFrac=1)
    ref = {k: (v if k == 'name' else float(v)) for k, v in ref.items()}
    lab = {c[0]: c[1].replace(' (mV)', '').removesuffix(' x') for c in VCOLS}     # 'Peak current x' -> 'Peak current'
    rows = [('Wild type', [wt[k] for k in keys], ('', 'WT'))]
    for key, dn, up, fmt in SWEEP:
        for role, val in (('down', dn), ('up', up)):
            r = dict(wt)
            if key == 'mutFrac':
                r.update({k: ref[k] for k in keys if k not in ('name', 'mutFrac', 'scn5aScale')})
                name = f"{lab[key]} {fmt.format(val)} ({ref['name']})"
            else:
                if key not in ('scn5aScale',):
                    r['mutFrac'] = 1
                name = f"{lab[key]} {fmt.format(val)}"
            r[key] = val
            r['name'] = name
            rows.append((name, [r[k] for k in keys], (key, role)))
    return rows


# numeric default range for 'Test array' (from VRANGE) and hard limits of each parameter
VRANGE_NUM = {'peakScale': (0.0, 1.5), 'mutFrac': (0.0, 1.0), 'scn5aScale': (0.0, 7.0),
              'dVact': (-10.0, 10.0), 'dVinact': (-15.0, 10.0), 'tauInactScale': (0.5, 3.0),
              'lateFrac': (0.0, 0.03), 'recScale': (0.3, 2.0)}
VLIMIT = {'peakScale': (0.0, 100.0), 'mutFrac': (0.0, 1.0), 'scn5aScale': (0.0, 1000.0),
          'dVact': (-100.0, 100.0), 'dVinact': (-100.0, 100.0), 'tauInactScale': (0.01, 100.0),
          'lateFrac': (0.0, 1.0), 'recScale': (0.01, 100.0)}
MUT_KEYS = ('peakScale', 'dVact', 'dVinact', 'tauInactScale', 'lateFrac', 'recScale')   # act on the altered pool


class ColumnButtonBar(QtWidgets.QWidget):
    """A 'Test array' button above each parameter column of the variant table, kept aligned
    with the columns when they are resized or scrolled."""
    def __init__(self, table, callback, cols):
        super().__init__()
        self.table = table; self.callback = callback
        self.setFixedHeight(26)
        self.btns = {}
        self.set_columns(cols)
        h = table.horizontalHeader()
        h.sectionResized.connect(self.relayout); h.geometriesChanged.connect(self.relayout)
        table.horizontalScrollBar().valueChanged.connect(self.relayout)
        QtCore.QTimer.singleShot(0, self.relayout)

    def set_columns(self, cols):
        """(Re)build one button per column 1.. from cols = [(key, label), ...]."""
        for b in self.btns.values():
            b.deleteLater()
        self.btns = {}
        for c in range(1, len(cols)):
            b = QtWidgets.QPushButton('Test array', self)
            b.setToolTip(f'Add an array of values of "{cols[c][1]}" to the variant table')
            b.clicked.connect(lambda _=False, c=c: self.callback(c))
            b.show()
            self.btns[c] = b
        QtCore.QTimer.singleShot(0, self.relayout)

    def resizeEvent(self, ev):
        super().resizeEvent(ev); self.relayout()

    def showEvent(self, ev):
        super().showEvent(ev); QtCore.QTimer.singleShot(0, self.relayout)

    def relayout(self, *args):
        h = self.table.horizontalHeader()
        x0 = self.table.frameWidth() + self.table.verticalHeader().width()
        for c, b in self.btns.items():
            x = x0 + h.sectionViewportPosition(c); w = h.sectionSize(c)
            vis = x + w > x0 and x < self.width()
            b.setVisible(vis and not h.isSectionHidden(c))
            b.setGeometry(int(x) + 2, 1, max(10, int(w) - 4), 24)


class ArrayDialog(QtWidgets.QDialog):
    """Pick how many values and which range of one variant-table column to add as variants.
    cols: the table's columns [(key, label)]; spec: the SPEC row for a setting column (None for
    the SCN5A columns). Setting columns get no suggested range: From/To start at the base row's value."""
    def __init__(self, parent, key, rows, cols=VCOLS, spec=None):
        super().__init__(parent)
        self.cols = cols; self.spec = spec
        lab = dict((c[0], c[1]) for c in cols)[key]
        self.key = key; self.rows = rows
        self.setWindowTitle(f'Test array: {lab}')
        form = QtWidgets.QFormLayout(self)
        self.spnN = QtWidgets.QSpinBox(); self.spnN.setRange(1, 500); self.spnN.setValue(12)
        self.spnLo = QtWidgets.QDoubleSpinBox(); self.spnHi = QtWidgets.QDoubleSpinBox()
        if spec is None:
            lo, hi = VRANGE_NUM.get(key, (0.0, 1.0)); lim = VLIMIT.get(key, (-1e6, 1e6))
            form.addRow(QtWidgets.QLabel(f'<b>{lab}</b><br>Typical variant range (reference): {VRANGE.get(key, "?")}'))
            dec = 4 if key == 'lateFrac' else 3; step = 10 ** -(dec - 1)
        else:
            _, _, _, kind, slo, shi, step, dec = spec
            lim = (slo, shi); lo = hi = slo
            if kind == 'i':
                dec = 0
            form.addRow(QtWidgets.QLabel(f'<b>{lab}</b> (setting <code>{key}</code>)<br>No suggested range: '
                                         f'set From and To (allowed {slo:g} to {shi:g}).'))
        for w, v in ((self.spnLo, lo), (self.spnHi, hi)):
            w.setDecimals(dec); w.setRange(*lim); w.setSingleStep(step); w.setValue(v)
        form.addRow('Number of values', self.spnN)
        form.addRow('From', self.spnLo); form.addRow('To', self.spnHi)
        self.cmbBase = QtWidgets.QComboBox(); self.cmbBase.addItems([r[0] for r in rows])
        self.cmbBase.setToolTip('The other parameters of the new rows are copied from this row.')
        form.addRow('Other parameters from row', self.cmbBase)
        self.chkMut = QtWidgets.QCheckBox('Set "Altered share of SCN5A pool" to 1 (the change acts only on the altered share)')
        self.chkMut.setVisible(key in MUT_KEYS)
        form.addRow(self.chkMut)
        self.lblPrev = QtWidgets.QLabel(); self.lblPrev.setWordWrap(True)
        form.addRow('Values', self.lblPrev)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText('Add variants')
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        form.addRow(bb)
        for w in (self.spnN, self.spnLo, self.spnHi):
            w.valueChanged.connect(self.preview)
        self.cmbBase.currentIndexChanged.connect(self.base_changed)
        self.base_changed(); self.preview()

    def base_changed(self, *args):
        keys = [c[0] for c in self.cols]
        base = dict(zip(keys, self.rows[max(0, self.cmbBase.currentIndex())]))
        if self.spec is not None:                     # setting column: start From/To at the base row's value
            try:
                v = float(base[self.key])
                self.spnLo.setValue(v); self.spnHi.setValue(v)
            except (ValueError, KeyError):
                pass
            self.chkMut.setChecked(False)
            return
        try:
            mf = float(base['mutFrac'])
        except ValueError:
            mf = 0.0
        self.chkMut.setChecked(self.key in MUT_KEYS and mf == 0.0)

    def values(self):
        v = np.linspace(self.spnLo.value(), self.spnHi.value(), self.spnN.value())
        if self.spec is not None and self.spec[3] == 'i':                # integer setting: round, drop repeats
            v = np.array(list(dict.fromkeys(int(round(x)) for x in v)))
        return v

    def preview(self, *args):
        v = self.values()
        self.lblPrev.setText(', '.join(f'{x:.4g}' for x in v))

    def new_rows(self):
        keys = [c[0] for c in self.cols]
        base = dict(zip(keys, self.rows[max(0, self.cmbBase.currentIndex())]))
        # name: '<short label> <value>' as for the SCN5A columns; a setting's label loses its
        # bracketed note, e.g. 'Delayed glial uptake max (mM/s)' -> 'Delayed glial uptake max'
        short = dict((c[0], c[1].split(' (')[0] if self.spec is not None else
                      c[1].replace(' (mV)', '').removesuffix(' x')) for c in self.cols)[self.key]
        unit = ' mV' if self.key in ('dVact', 'dVinact') else ''
        pre = 'x' if self.key.endswith('Scale') and self.spec is None else ''
        out = []
        for x in self.values():
            r = dict(base)
            r[self.key] = f'{x:.6g}'
            if self.key in MUT_KEYS and self.chkMut.isChecked():
                r['mutFrac'] = '1'
            r['name'] = f'{short} {x:+.4g}{unit}' if unit else f'{short} {pre}{x:.4g}'
            out.append([r[k] for k in keys])
        return out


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
        self.extra = []                                  # setting columns added after the SCN5A ones (SPEC keys)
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
        self.table.setHorizontalHeaderLabels([c[1] + (f'\n({VRANGE[c[0]]})' if c[0] in VRANGE else '') for c in VCOLS])
        self.table.horizontalHeaderItem(1).setToolTip('Ranges: typical SCN5A disease-variant values, approximate (VRANGE in csd_gui.py)')
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        for row in VDEFAULT:
            self.add_row(row)
        self.table.setColumnWidth(0, 230)
        for c in range(1, len(VCOLS)):
            self.table.setColumnWidth(c, 165)
        self.table.setMinimumHeight(70)                 # drag the divider below to show more rows
        self.colBar =ColumnButtonBar(self.table, self.test_array, self.cols())
        hh = self.table.horizontalHeader(); hh.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        hh.customContextMenuRequested.connect(self.header_menu)
        bCol = QtWidgets.QPushButton('Add setting column')
        bCol.setToolTip('Add a column for any setting in the left panel, so each variant can have its own value.\n'
                        'Right-click a setting column header to remove it.')
        bCol.clicked.connect(self.pick_setting_column)
        bAdd = QtWidgets.QPushButton('Add variant'); bAdd.clicked.connect(self.add_copy)
        bDel = QtWidgets.QPushButton('Remove selected'); bDel.clicked.connect(self.del_row)
        self.btnRun = QtWidgets.QPushButton('Run all variants'); self.btnRun.clicked.connect(self.start)
        self.btnSweep = QtWidgets.QPushButton('Run SCN5A sweep')
        self.btnSweep.setToolTip('Replace the variant table with wild type + each of the 8 SCN5A parameters\n'
                                 'down and up (17 runs; values in SWEEP in csd_gui.py) and run them.\n'
                                 'Results: SCN5A sweep tab, one sub-tab per parameter.')
        self.btnSweep.clicked.connect(self.start_sweep)
        self.btnWire = QtWidgets.QPushButton('Wiring diagram')
        self.btnWire.setToolTip('Draw the network the selected variant row (or the first) will build:\n'
                                'same seed and settings, no simulation run.')
        self.btnWire.clicked.connect(self.show_wiring); self.wireWins = []
        self.btnCancel = QtWidgets.QPushButton('Cancel'); self.btnCancel.setEnabled(False); self.btnCancel.clicked.connect(self.cancel)
        self.btnExport = QtWidgets.QPushButton('Export figures (PNG)')
        self.btnExport.setToolTip(f'Save every result figure as PNG in a new folder under\n{RESULTS_DIR}')
        self.btnExport.clicked.connect(self.export_figures)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1000)
        self.spnProc = QtWidgets.QSpinBox(); self.spnProc.setRange(1, max(1, os.cpu_count() or 1))
        self.spnProc.setValue(max(1, min(8, (os.cpu_count() or 2) - 1)))
        self.spnProc.setToolTip('Variants run in parallel, one per process (CPU core). 1 = one after another.')
        self.lblStatus = QtWidgets.QLabel('Ready. The first run after an install or code change compiles the model (~10-20 s).')
        self.lblStatus.setWordWrap(True)
        btns = QtWidgets.QHBoxLayout()
        for b in (bAdd, bDel, bCol): btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(QtWidgets.QLabel('Processes')); btns.addWidget(self.spnProc)
        for b in (self.btnWire, self.btnRun, self.btnSweep, self.btnCancel, self.btnExport): btns.addWidget(b)
        top = QtWidgets.QVBoxLayout()
        top.addWidget(QtWidgets.QLabel('Variants (edit cells directly; each row is one simulation with the same network and seed)'))
        top.addWidget(self.colBar); top.addWidget(self.table, 1)
        top.addLayout(btns); top.addWidget(self.bar); top.addWidget(self.lblStatus)
        topw = QtWidgets.QWidget(); topw.setLayout(top)

        # ---- result tabs -----------------------------------------------------------
        self.tabs = QtWidgets.QTabWidget()
        self.tTop = TopDownTab()
        self.tArr = PlotTab(); self.tTime = PlotTab(); self.tCmp = PlotTab()
        self.tabs.addTab(self.tTop, 'Top-down'); self.tabs.addTab(self.tArr, 'Arrival')
        self.tabs.addTab(self.tTime, 'Time courses'); self.tabs.addTab(self.tCmp, 'Compare')
        self.btnCmpWide = QtWidgets.QPushButton('Open in new window (legend off plots, spaced bars)')
        self.btnCmpWide.clicked.connect(self.open_compare_window); self.cmpWins = []
        hb = QtWidgets.QHBoxLayout(); hb.addWidget(self.btnCmpWide); hb.addStretch(1)
        self.tCmp.layout().insertLayout(0, hb)
        self.tSweep = QtWidgets.QTabWidget()                        # one sub-tab per SCN5A parameter
        self.sweepTabs = {}
        lab = {c[0]: c[1] for c in VCOLS}
        for key, *_ in SWEEP:
            t = PlotTab(figsize=(12, 7)); self.sweepTabs[key] = t; self.tSweep.addTab(t, lab[key])
        self.tabs.addTab(self.tSweep, 'SCN5A sweep')
        self.cmbTime = QtWidgets.QComboBox(); self.cmbTime.setMinimumWidth(230); self.cmbTime.currentIndexChanged.connect(self.draw_time_tab)
        self.tTime.layout().insertWidget(0, self.cmbTime)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical); right.addWidget(topw); right.addWidget(self.tabs)
        right.setStretchFactor(0, 0); right.setStretchFactor(1, 1); right.setSizes([260, 640])
        split = QtWidgets.QSplitter(); split.addWidget(scroll); split.addWidget(right); split.setStretchFactor(1, 1); split.setSizes([340, 1160])
        self.setCentralWidget(split)

        m = self.menuBar().addMenu('File')
        a1 = m.addAction('Save results...'); a1.triggered.connect(self.save_results)
        a2 = m.addAction('Load results...'); a2.triggered.connect(self.load_results)
        a3 = m.addAction('Export figures (PNG)'); a3.triggered.connect(self.export_figures)

    # ---- variant table ----------------------------------------------------------
    def cols(self):
        """Table columns [(key, label)]: the SCN5A columns, then any setting columns."""
        return VCOLS + [(k, SPEC_BY_KEY[k][2]) for k in self.extra]

    def widget_text(self, key):
        w = self.widgets[key]
        return str(w.value()) if isinstance(w, QtWidgets.QSpinBox) else f'{w.value():.6g}'

    def add_row(self, vals, pad=None):
        """Append a row; setting columns missing from vals are taken from pad (by key) or the left panel."""
        vals = list(vals)
        for k in self.extra[len(vals) - len(VCOLS):] if len(vals) >= len(VCOLS) else []:
            vals.append(pad[k] if pad and k in pad else self.widget_text(k))
        r = self.table.rowCount(); self.table.insertRow(r)
        for c, v in enumerate(vals):
            self.table.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))

    def pick_setting_column(self):
        opts = [(f'{g}: {label}', key) for g, key, label, *_ in SPEC if key not in self.extra]
        if not opts:
            return
        item, ok = QtWidgets.QInputDialog.getItem(self, 'Add setting column',
                                                  'Setting to vary per variant (left-panel value fills existing rows):',
                                                  [o[0] for o in opts], 0, False)
        if ok and item:
            self.add_setting_column(dict(opts)[item])

    def add_setting_column(self, key):
        self.extra.append(key)
        c = self.table.columnCount(); self.table.insertColumn(c)
        self.table.setHorizontalHeaderItem(c, QtWidgets.QTableWidgetItem(SPEC_BY_KEY[key][2] + '\n(setting)'))
        self.table.horizontalHeaderItem(c).setToolTip(f'{key}: set per variant. Right-click to remove this column.')
        self.table.setColumnWidth(c, 165)
        for r in range(self.table.rowCount()):
            self.table.setItem(r, c, QtWidgets.QTableWidgetItem(self.widget_text(key)))
        w = self.widgets[key]; w.setEnabled(False)
        w.setToolTip('Set per variant in the variant table (setting column). Remove the column to use this field.')
        self.colBar.set_columns(self.cols())
        self.lblStatus.setText(f'Added setting column "{SPEC_BY_KEY[key][2]}". Edit it per row, or use its "Test array" button.')

    def header_menu(self, pos):
        c = self.table.horizontalHeader().logicalIndexAt(pos)
        if c < len(VCOLS):
            return
        key = self.extra[c - len(VCOLS)]
        menu = QtWidgets.QMenu(self)
        act = menu.addAction(f'Remove column "{SPEC_BY_KEY[key][2]}"')
        if menu.exec_(self.table.horizontalHeader().mapToGlobal(pos)) == act:
            self.table.removeColumn(c); self.extra.remove(key)
            w = self.widgets[key]; w.setEnabled(True); w.setToolTip('')
            self.colBar.set_columns(self.cols())

    def add_copy(self):
        r = self.table.currentRow()
        r = self.table.rowCount() - 1 if r < 0 else r
        vals = [self.table.item(r, c).text() for c in range(self.table.columnCount())]
        vals[0] += ' (copy)'
        self.add_row(vals)

    def test_array(self, col):
        rows = [[self.table.item(r, c).text() if self.table.item(r, c) else '' for c in range(self.table.columnCount())]
                for r in range(self.table.rowCount())]
        if not rows:
            rows = [[str(v) for v in VDEFAULT[0]]]
        cols = self.cols(); key = cols[col][0]
        dlg = ArrayDialog(self, key, rows, cols, SPEC_BY_KEY.get(key) if col >= len(VCOLS) else None)
        if self.table.currentRow() >= 0:
            dlg.cmbBase.setCurrentIndex(self.table.currentRow())
        if dlg.exec_() == QtWidgets.QDialog.Accepted:
            new = dlg.new_rows()
            for vals in new:
                self.add_row(vals)
            self.table.scrollToBottom()
            self.lblStatus.setText(f'Added {len(new)} variants of "{cols[col][1]}". Press "Run all variants" to run them.')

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

    def jobs(self, tags=None):
        base = self.collect(); jobs = []
        for r in range(self.table.rowCount()):
            row = [self.table.item(r, c).text() for c in range(self.table.columnCount())]
            v = dict(zip([c[0] for c in self.cols()], row))
            P = copy.deepcopy(base)
            P['mut'] = dict(peakScale=float(v['peakScale']), dVact=float(v['dVact']), dVinact=float(v['dVinact']),
                            tauInactScale=float(v['tauInactScale']), lateFrac=float(v['lateFrac']), recScale=float(v['recScale']))
            P['mutFrac'] = float(v['mutFrac']); P['scn5aScale'] = float(v['scn5aScale'])
            for key in self.extra:                                 # setting columns override the left panel
                _, _, label, kind, lo, hi, *_ = SPEC_BY_KEY[key]
                try:
                    x = float(v[key])
                except ValueError:
                    raise ValueError(f'Row {r + 1}, "{label}": "{v[key]}" is not a number')
                if not lo <= x <= hi:
                    raise ValueError(f'Row {r + 1}, "{label}": {x:g} is outside {lo:g} to {hi:g}')
                set_path(P, key, int(round(x)) if kind == 'i' else x)
            if 'k.NG' in self.extra:
                P['k']['NG'] = int(P['k']['NG'])
            if tags is not None:
                P['_sweep'] = tags[r]                              # (parameter, 'WT' / 'down' / 'up')
            jobs.append((v['name'], P))
        return jobs

    def show_wiring(self):
        try:
            jobs = self.jobs()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Check inputs', str(e)); return
        if not jobs:
            QtWidgets.QMessageBox.information(self, 'Wiring diagram', 'Add a variant row first.'); return
        r = self.table.currentRow(); r = r if 0 <= r < len(jobs) else 0
        name, P = jobs[r]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            w = WiringWindow(self, P, name)
        except Exception:
            QtWidgets.QMessageBox.critical(self, 'Wiring diagram', traceback.format_exc()); return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        w.show(); self.wireWins = [x for x in self.wireWins if x.isVisible()] + [w]

    # ---- run -----------------------------------------------------------------------------
    def start_sweep(self):
        rows = [[self.table.item(r, c).text() for c in range(self.table.columnCount())]
                for r in range(self.table.rowCount())]
        try:
            sw = sweep_rows(rows)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Check the variant table', str(e)); return
        pad = dict(zip([c[0] for c in self.cols()], rows[0])) if rows else None   # setting columns: first row's values
        self.table.setRowCount(0)
        for name, vals, _ in sw:
            self.add_row(vals, pad)
        self.start(tags=[t for _, _, t in sw])

    def start(self, tags=None):
        if not isinstance(tags, list):
            tags = None                                            # clicked() passes a bool
        try:
            jobs = self.jobs(tags)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, 'Check inputs', str(e)); return
        self.btnRun.setEnabled(False); self.btnSweep.setEnabled(False); self.btnCancel.setEnabled(True); self.bar.setValue(0)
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
        self.btnRun.setEnabled(True); self.btnSweep.setEnabled(True); self.btnCancel.setEnabled(False)
        self.lblStatus.setText(msg.splitlines()[-1] if msg != 'Cancelled' else 'Cancelled')
        if msg != 'Cancelled':
            QtWidgets.QMessageBox.critical(self, 'Simulation failed', msg)

    def on_done(self, outs):
        self.btnRun.setEnabled(True); self.btnSweep.setEnabled(True); self.btnCancel.setEnabled(False); self.bar.setValue(1000)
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
        swept = any('_sweep' in o['P'] for o in outs)
        wt = [o for o in outs if o['P'].get('_sweep', ('', ''))[1] == 'WT']
        for key, t in self.sweepTabs.items():
            trio = wt[:1] + [o for o in outs if o['P'].get('_sweep', ('', ''))[0] == key]
            draw_sweep(t.fig, trio, key); t.canvas.draw_idle()
        self.tabs.setCurrentWidget(self.tSweep if swept else self.tTop)

    def open_compare_window(self):
        if not self.outs:
            QtWidgets.QMessageBox.information(self, 'Compare', 'No results yet.'); return
        w = CompareWindow(self, self.outs); w.show()
        self.cmpWins = [x for x in self.cmpWins if x.isVisible()] + [w]

    def draw_time_tab(self):
        if self.outs:
            draw_time(self.tTime.fig, self.outs[max(0, self.cmbTime.currentIndex())]); self.tTime.canvas.draw_idle()

    # ---- export ------------------------------------------------------------------------------------
    def export_figures(self):
        """Every result figure as PNG in results/<date>_<time>_<variants>/:
        01 top-down (each variant, current time point and Vm metric), 02 arrival, 03 time courses
        (each variant), 04 compare, 05 SCN5A sweep (each parameter with sweep results)."""
        outs = self.outs
        if not outs:
            QtWidgets.QMessageBox.information(self, 'Export figures', 'No results to export yet.'); return
        swept = [k for k, *_ in SWEEP if any(o['P'].get('_sweep', ('', ''))[0] == k for o in outs)]
        tag = 'SCN5A-sweep' if swept else (slug(outs[0]['label'], 30) if len(outs) == 1 else f'{len(outs)}-variants')
        folder = os.path.join(RESULTS_DIR, f"{time.strftime('%Y-%m-%d_%H%M%S')}_{tag}")
        os.makedirs(folder, exist_ok=True)
        dpi = 150; saved = []
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            def save(fig, name):
                fn = os.path.join(folder, name + '.png'); fig.savefig(fn, dpi=dpi); saved.append(fn)
            td = self.tTop; i0 = td.cmbVar.currentIndex(); s0 = td.slider.value()
            for i, o in enumerate(outs):                    # top-down at the current slider time
                td.cmbVar.setCurrentIndex(i)                # (switching variant resets the slider)
                s = min(s0, len(o['tSnap']) - 1); td.slider.setValue(s); td.refresh()
                save(td.fig, f"01_topdown_{i + 1:02d}_{slug(o['label'])}_t{o['tSnap'][s]:.0f}s")
            td.cmbVar.setCurrentIndex(i0); td.slider.setValue(s0)
            f = Figure(figsize=(12, max(4.5, 3.3 * len(outs))), constrained_layout=True)
            draw_arrival(f, outs); save(f, '02_arrival_all-variants')
            for i, o in enumerate(outs):
                f = Figure(figsize=(12, 6.5), constrained_layout=True)
                draw_time(f, o); save(f, f"03_time-courses_{i + 1:02d}_{slug(o['label'])}")
            f = Figure(figsize=(12, 4.5), constrained_layout=True)
            draw_compare(f, outs); save(f, '04_compare_all-variants')
            f = Figure(figsize=compare_wide_size(len(outs)), constrained_layout=True)
            draw_compare_wide(f, outs); save(f, '04b_compare_all-variants_wide')
            wt = [o for o in outs if o['P'].get('_sweep', ('', ''))[1] == 'WT']
            for j, key in enumerate(swept):
                trio = wt[:1] + [o for o in outs if o['P'].get('_sweep', ('', ''))[0] == key]
                f = Figure(figsize=(12, 7), constrained_layout=True)
                draw_sweep(f, trio, key); save(f, f'05_scn5a-sweep_{j + 1}_{key}')
        except Exception:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, 'Export figures', traceback.format_exc()); return
        QtWidgets.QApplication.restoreOverrideCursor()
        self.lblStatus.setText(f'Exported {len(saved)} figures to {folder}')
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(folder))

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
