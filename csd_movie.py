"""
csd_movie.py - "cinematic" reconstruction of one simulation as an mp4 (no GUI code).

Uses the 10 ms data stored by run_model: spike counts per 10 ms bin (o['spk']) and Vm every
10 ms (o['V']), plus the [K+]o snapshots (o['Ksnap'], every snapDt) for an optional haze.

  black background; each neuron a faint point that flashes (core + halo) when it fires,
  with a fading trail; colour by type (E gold, PV cyan, SST green, VIP magenta)
  dull red ember on cells held depolarised (Vm > -40 mV): the spreading-depression state
  faint violet haze where [K+]o is raised (interpolated between snapshots in time and space)

Frames are drawn with numpy in parallel worker processes (frames are independent once the
fading glow is computed for all frames up front) and piped in order as raw RGB to ffmpeg.
Encoding uses the GPU (NVIDIA NVENC, h264_nvenc) when a quick probe shows it works, else
libx264 on the CPU. Needs ffmpeg on the PATH.

  render_movie(o, filename, fps=30, step_bins=5, t0=None, t1=None, size=1080, workers=None, ...)
"""
import os, shutil, subprocess, sys
import multiprocessing as mp
import numpy as np

TYPE_COL = np.array([[1.00, 0.80, 0.45],      # E: warm gold
                     [0.30, 0.80, 1.00],      # PV: cyan
                     [0.40, 1.00, 0.50],      # SST: green
                     [1.00, 0.40, 0.90]])     # VIP: magenta
TYPE_NAME = ['E', 'PV', 'SST', 'VIP']
EMBER = np.array([0.95, 0.18, 0.05])
HAZE = np.array([0.35, 0.10, 0.75])


def ffmpeg_path():
    p = shutil.which('ffmpeg')
    if p:
        return p
    try:
        import matplotlib
        q = matplotlib.rcParams.get('animation.ffmpeg_path', 'ffmpeg')
        return shutil.which(q)
    except Exception:
        return None


def _sprite(sigma, rad):
    r = np.arange(-rad, rad + 1)
    return np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2.0 * sigma ** 2))


def _add(img, spr, cx, cy, col):
    """Additively blend sprite spr (centred at pixel cx, cy) times colour col into img."""
    rad = spr.shape[0] // 2
    H, W = img.shape[:2]
    x0, x1 = cx - rad, cx + rad + 1; y0, y1 = cy - rad, cy + rad + 1
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = spr.shape[1] - max(0, x1 - W), spr.shape[0] - max(0, y1 - H)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] += spr[sy0:sy1, sx0:sx1, None] * col[None, None, :]


def _bilinear_index(n_src, n_dst):
    pos = (np.arange(n_dst) + 0.5) / n_dst * n_src - 0.5
    pos = np.clip(pos, 0, n_src - 1)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, n_src - 1)
    return i0, i1, (pos - i0)


def estimate(o, fps, step_bins, t0=None, t1=None):
    """(number of frames, video length in s) for these settings."""
    dt = o['P']['recDt'] / 1000.0
    nRec = o['spk'].shape[1]
    t0 = 0.0 if t0 is None else t0; t1 = nRec * dt if t1 is None else t1
    nfr = max(1, int((t1 - t0) / (dt * step_bins)))
    return nfr, nfr / fps


_NVENC = {}


def nvenc_ok(ff):
    """True if ffmpeg can encode with NVIDIA NVENC on this machine (probed once, cached)."""
    if ff not in _NVENC:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
        try:
            r = subprocess.run([ff, '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=256x256:d=0.2',
                                '-c:v', 'h264_nvenc', '-f', 'null', '-'], capture_output=True, timeout=30,
                               creationflags=flags)
            _NVENC[ff] = r.returncode == 0
        except Exception:
            _NVENC[ff] = False
    return _NVENC[ff]


# ---- per-frame drawing (runs in worker processes; static data set once by _init) -----------
_ST = None


def _init(st):
    global _ST
    _ST = st
    from PIL import ImageFont
    try:
        st['font'] = ImageFont.truetype('arial.ttf', max(12, st['S'] // 40))
        st['small'] = ImageFont.truetype('arial.ttf', max(10, st['S'] // 60))
    except Exception:
        st['font'] = st['small'] = ImageFont.load_default()


def _frame(f):
    """RGB bytes of frame f."""
    from PIL import Image, ImageDraw
    st = _ST
    S, Wd, pad, panel = st['S'], st['Wd'], st['pad'], st['panel']
    px, py, ty = st['px'], st['py'], st['ty']
    glow = st['glow'][f]; vm = st['vm'][f]; t = st['tf'][f]
    img = np.zeros((S, Wd, 3), np.float32)
    if st['use_k']:                                           # haze from [K+]o excess
        tS, Ks = st['tS'], st['Ks']
        j = np.searchsorted(tS, t)
        if j <= 0:
            Kf = Ks[0]
        elif j >= len(tS):
            Kf = Ks[-1]
        else:
            w = (t - tS[j - 1]) / (tS[j] - tS[j - 1]); Kf = (1 - w) * Ks[j - 1] + w * Ks[j]
        Kf = Kf[::-1]                                         # row 0 = top (y = L)
        r0, r1, rw = st['r0'], st['r1'], st['rw']
        Kr = Kf[r0] * (1 - rw[:, None]) + Kf[r1] * rw[:, None]
        Kp = Kr[:, r0] * (1 - rw[None, :]) + Kr[:, r1] * rw[None, :]
        h = np.clip((Kp - st['K0']) / 50.0, 0, 1) ** 0.7 * 0.55
        img[pad:pad + panel, pad:pad + panel] += h[:, :, None] * HAZE[None, None, :]
    dot, core, halo = st['dot'], st['core'], st['halo']
    for i in range(px.size):
        col = TYPE_COL[ty[i]]
        _add(img, dot, px[i], py[i], col * 0.35)              # resting point
        if st['show_depol'] and vm[i] > -40.0:
            _add(img, halo, px[i], py[i], EMBER * 0.35)
            _add(img, core, px[i], py[i], EMBER * 0.9)
        if glow[i] > 0.02:
            _add(img, halo, px[i], py[i], col * 0.45 * glow[i])
            _add(img, core, px[i], py[i], col * 1.6 * glow[i])
    out = (1.0 - np.exp(-1.6 * img)) * 255.0                  # soft tone mapping (bloom-like)
    im = Image.fromarray(out.astype(np.uint8))
    d = ImageDraw.Draw(im); font, small = st['font'], st['small']
    tx = S + int(0.01 * S)
    d.text((tx, pad), st['label'], fill=(235, 235, 235), font=font)
    d.text((tx, pad + int(S * 0.05)), f't = {t:7.2f} s', fill=(235, 235, 235), font=font)
    yy = pad + int(S * 0.14)
    for c in range(4):
        cc = tuple(int(255 * v) for v in TYPE_COL[c])
        d.ellipse([tx, yy + 4, tx + S // 80, yy + 4 + S // 80], fill=cc)
        d.text((tx + S // 50, yy), TYPE_NAME[c] + ' spike', fill=cc, font=small); yy += int(S * 0.035)
    if st['show_depol']:
        cc = tuple(int(255 * v) for v in EMBER)
        d.ellipse([tx, yy + 4, tx + S // 80, yy + 4 + S // 80], fill=cc)
        d.text((tx + S // 50, yy), 'Vm > -40 mV (depolarised)', fill=cc, font=small); yy += int(S * 0.035)
    if st['use_k']:
        cc = tuple(int(255 * v) for v in HAZE * 1.4)
        d.text((tx, yy), '[K+]o haze: 3.5 -> 50+ mM', fill=cc, font=small)
    sb = 0.5 / st['L'] * panel                                # 0.5 mm scale bar
    d.line([pad, S - pad // 2, pad + sb, S - pad // 2], fill=(200, 200, 200), width=max(2, S // 400))
    d.text((pad, S - pad // 2 - int(S * 0.035)), '0.5 mm', fill=(200, 200, 200), font=small)
    d.text((tx, S - pad // 2 - int(S * 0.035)), st['footer'], fill=(130, 130, 130), font=small)
    return im.tobytes()


def render_movie(o, filename, fps=30, step_bins=5, t0=None, t1=None, size=1080, show_k=True,
                 show_depol=True, decay=0.72, progress=None, workers=None, gpu=True):
    """Write the movie. progress(frac) may return True to cancel (the file is then removed).
    workers: drawing processes (default: CPU cores - 2, at most 16; 1 = draw here).
    gpu: encode with NVENC if available. Returns True if finished, False if cancelled."""
    ff = ffmpeg_path()
    if not ff:
        raise RuntimeError('ffmpeg was not found on the PATH (install it, e.g. "winget install ffmpeg").')

    net = o['net']; P = o['P']; L = float(P['L'])
    x, y, ty = net['x'], net['y'], net['type']
    dt = P['recDt'] / 1000.0                                  # s per stored bin (10 ms)
    spk = o['spk']; V = o['V']; nRec = spk.shape[1]
    i0 = 0 if t0 is None else max(0, int(round(t0 / dt)))
    i1 = nRec if t1 is None else min(nRec, int(round(t1 / dt)))
    step = max(1, int(step_bins))
    starts = list(range(i0, i1 - step + 1, step)) or [i0]
    nfr = len(starts)

    # per-frame state computed up front (the glow is the only thing carried between frames)
    glow = np.zeros((nfr, x.size), np.float32); vm = np.zeros((nfr, x.size), np.float32)
    g = np.zeros(x.size)
    for f, b in enumerate(starts):
        g = g * decay + np.minimum(spk[:, b:b + step].sum(1).astype(float), 3.0)
        glow[f] = g; vm[f] = V[:, min(b + step - 1, V.shape[1] - 1)]
    tf = (np.array(starts) + step) * dt

    # layout: square tissue panel, black margins; side legend strip
    S = int(size) // 2 * 2                                    # even height for yuv420p
    pad = int(0.06 * S); panel = S - 2 * pad
    Wd = (S + int(0.30 * S)) // 2 * 2                         # extra width on the right for text
    st = dict(S=S, Wd=Wd, pad=pad, panel=panel, L=L, ty=np.asarray(ty),
              px=(pad + x / L * panel).astype(int), py=(pad + (L - y) / L * panel).astype(int),
              core=_sprite(max(1.2, S / 700), int(max(3, S / 120))),
              halo=_sprite(max(4.0, S / 75), int(max(10, S / 22))),
              dot=_sprite(max(1.0, S / 900), int(max(2, S / 250))),
              glow=glow, vm=vm, tf=tf, show_depol=bool(show_depol), label=str(o.get('label', '')),
              footer=f'{step * dt * 1000:.0f} ms per frame, {fps} fps')
    Ks, tS = o.get('Ksnap'), o.get('tSnap')
    st['use_k'] = bool(show_k and Ks is not None and len(Ks) > 0)
    if st['use_k']:
        st['r0'], st['r1'], st['rw'] = _bilinear_index(Ks.shape[1], panel)
        st['Ks'] = np.asarray(Ks, np.float32); st['tS'] = np.asarray(tS, float)
        st['K0'] = float(P.get('Ko0', P['k'].get('K0', 3.5)))   # resting [K+]o (new / old models)

    if gpu and nvenc_ok(ff):
        enc = ['-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', '19', '-b:v', '0']
    else:
        enc = ['-c:v', 'libx264', '-crf', '18', '-preset', 'medium']
    cmd = [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{Wd}x{S}', '-r', str(fps), '-i', '-', *enc, '-pix_fmt', 'yuv420p', filename]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)

    if workers is None:
        workers = max(1, min(16, (os.cpu_count() or 2) - 2))
    workers = max(1, min(int(workers), nfr))
    main_file = getattr(sys.modules.get('__main__'), '__file__', None)
    if not (main_file and os.path.isfile(main_file)):
        workers = 1                      # spawned workers must re-import the main script from a file
    pool = None
    cancelled = False
    try:
        if workers > 1:
            pool = mp.get_context('spawn').Pool(workers, initializer=_init, initargs=(st,))
            frames = pool.imap(_frame, range(nfr), chunksize=4)          # in order
        else:
            _init(st)
            frames = (_frame(f) for f in range(nfr))
        for f, buf in enumerate(frames):
            proc.stdin.write(buf)
            if progress is not None and progress((f + 1) / nfr):
                cancelled = True
                break
    finally:
        if pool is not None:
            if cancelled:
                pool.terminate()
            else:
                pool.close()
            pool.join()
        try:
            proc.stdin.close()
        except Exception:
            pass
        err = proc.stderr.read().decode(errors='ignore'); proc.wait()
    if cancelled:
        try:
            os.remove(filename)
        except OSError:
            pass
        return False
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg failed: {err.strip()[-500:]}')
    return True
