#!/usr/bin/env python3
"""
kager_script.py - run the Kager, Wadman & Somjen (2000) single-neuron protocols.

    python kager_script.py                       # all paper protocols (Figs 3, 4, 5-7, 8, 9, 10)
    python kager_script.py "Fig 3" "Fig 9"       # protocols whose name starts with these
    python kager_script.py all --set Rc=50 --set ghkScale=0.5 --set gNaP=0.06,0.06
    python kager_script.py --list

For each protocol: a PNG laid out like the paper's figures (soma and dendrite Vm with
ENa and EK, ion concentrations, currents) and a printed summary next to the outcome the
paper reports. Output goes to ./kager_out unless --out is given. The model is in
kager_cell.py; its docstring lists every value the paper does not state.
"""
import sys, os, argparse, multiprocessing as mp
import numpy as np
import matplotlib
matplotlib.use('Agg') if __name__ == '__main__' else None
import matplotlib.pyplot as plt
import kager_cell as kc


def spike_times(t, v, thr=-20.0):
    i = np.where((v[:-1] < thr) & (v[1:] >= thr))[0]
    return t[i]


def metrics(o):
    """Numbers to compare with the paper's description of each figure."""
    P = o['P']; t = o['t']; v = o['Vs']
    stimEnd = (P['stimStart'] + P['stimDur']) / 1000
    ts = spike_times(t, v)
    after = t > stimEnd
    dep = (v > -45) & after                                    # SD-like: depolarised > -45 mV after stimulus
    runs = np.diff(np.concatenate([[0], dep.astype(int), [0]]))
    st, en = np.where(runs == 1)[0], np.where(runs == -1)[0]
    longest = max([t[min(e, len(t) - 1)] - t[s] for s, e in zip(st, en)], default=0.0)
    back = np.where(after & (np.abs(v - P['Vrest']) < 1.0) & (t > (ts.max() if ts.size else 0)))[0]
    return dict(
        spikes=int(ts.size), spikes_after=int((ts > stimEnd).sum()),
        last_spike=float(ts.max()) if ts.size else np.nan,
        sd_duration=float(longest),
        peak_Ko_soma=float(o['Kos'].max()), peak_Ko_dend=float(o['Kod'].max()),
        min_Nao_soma=float(o['Naos'].min()), min_Nao_dend=float(o['Naod'].min()),
        min_V_after=float(v[after].min()) if after.any() else np.nan,
        V_end=float(v[-1]), Ko_end=float(o['Kos'][-1]),
        back_to_rest=float(t[back[0]]) if back.size else np.nan,
        Rin_rest=float(o['Rin_rest']))


def format_metrics(m):
    return (f"  spikes {m['spikes']} ({m['spikes_after']} after the stimulus; last at {m['last_spike']:.2f} s)\n"
            f"  longest depolarisation > -45 mV after stimulus: {m['sd_duration']:.1f} s\n"
            f"  peak [K]o soma / dendrite: {m['peak_Ko_soma']:.1f} / {m['peak_Ko_dend']:.1f} mM;"
            f"  min [Na]o: {m['min_Nao_soma']:.1f} / {m['min_Nao_dend']:.1f} mM\n"
            f"  most negative Vm after stimulus {m['min_V_after']:.1f} mV; end Vm {m['V_end']:.1f} mV, end [K]o {m['Ko_end']:.1f} mM;"
            f"  first back within 1 mV of rest after firing: {m['back_to_rest']:.1f} s\n"
            f"  resting input resistance {m['Rin_rest']:.0f} MOhm")


def plot_cell(fig, o, title=''):
    """Paper-style panels: Vm/ENa/EK (soma, dendrite), concentrations, currents."""
    fig.clf()
    t = o['t']; P = o['P']
    ax = fig.subplots(3, 2, sharex=True)
    s0, s1 = P['stimStart'] / 1000, (P['stimStart'] + P['stimDur']) / 1000
    for j, (c, name) in enumerate((('s', 'Soma'), ('d', 'Dendrite'))):
        a = ax[0, j]
        a.plot(t, o['V' + c], 'k', lw=0.6, label='Vm')
        a.plot(t, o['ENa' + c], 'r', lw=1.2, label='E$_{Na}$')
        a.plot(t, o['EK' + c], 'b', lw=1.2, label='E$_K$')
        a.axvspan(s0, s1, color='0.85', zorder=0)
        a.set_ylabel('mV'); a.set_title(f'{name}: V$_m$, E$_{{Na}}$, E$_K$'); a.legend(fontsize=7, loc='upper right')
        a = ax[1, j]
        a.plot(t, o['Ko' + c], 'b', lw=1.2, label='[K$^+$]$_o$')
        a.plot(t, o['Nao' + c], 'r', lw=1.2, label='[Na$^+$]$_o$')
        a.plot(t, o['Nai' + c], 'r--', lw=1.0, label='[Na$^+$]$_i$')
        a.plot(t, o['Ki' + c], 'b--', lw=1.0, label='[K$^+$]$_i$')
        a.set_ylabel('mM'); a.set_title(f'{name}: concentrations'); a.legend(fontsize=7, loc='upper right', ncol=2)
        a = ax[2, j]
        if c == 's':
            a.plot(t, o['INaTs'], 'r', lw=0.6, label='I$_{Na,T}$')
        a.plot(t, o['INaP' + c], 'm', lw=1.0, label='I$_{Na,P}$')
        a.plot(t, o['IK' + c], 'b', lw=0.6, label='I$_K$ (DR+A)')
        if np.any(o['INMDA' + c] != 0):
            a.plot(t, o['INMDA' + c], 'g', lw=1.0, label='I$_{NMDA}$')
        a.plot(t, o['Ipump' + c], 'k', lw=1.0, label='pump (net)')
        lim = np.nanpercentile(np.abs(np.concatenate([o['INaP' + c], o['IK' + c], o['Ipump' + c]])), 99.5) * 1.3 + 1
        a.set_ylim(-lim, lim)
        a.set_ylabel('uA/cm$^2$ (out +)'); a.set_xlabel('time (s)'); a.set_title(f'{name}: currents')
        a.legend(fontsize=7, loc='upper right', ncol=2)
    if title:
        fig.suptitle(title, fontsize=10)


def parse_set(P, items):
    for it in items or []:
        k, v = it.split('=', 1)
        cur = P[k]
        if isinstance(cur, np.ndarray):
            P[k] = np.array([float(x) for x in v.split(',')])
        elif isinstance(cur, str):
            P[k] = v
        else:
            P[k] = float(v)
    return P


def _job(args):
    name, sets = args
    P = kc.apply_preset(parse_set(kc.default_cell(), sets), name)
    P = parse_set(P, sets)                                     # --set wins over the preset
    o = kc.run_cell(P)
    return name, o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('protocols', nargs='*', default=['all'])
    ap.add_argument('--out', default='kager_out')
    ap.add_argument('--set', action='append', help='override a parameter, e.g. Rc=50 or gNaP=0.06,0.06')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        for n, (d, _, res) in kc.PRESETS.items():
            print(f'{n}\n    protocol: {d}\n    paper:    {res}')
        return
    names = list(kc.PRESETS) if a.protocols == ['all'] else \
        [n for n in kc.PRESETS if any(n.lower().startswith(p.lower()) for p in a.protocols)]
    if not names:
        sys.exit('No matching protocol; use --list')
    os.makedirs(a.out, exist_ok=True)
    kc.run_cell(dict(kc.default_cell(), T=10.0, tSettle=10.0))            # compile once
    with mp.get_context('spawn').Pool(min(len(names), os.cpu_count() or 1)) as pool:
        res = pool.map(_job, [(n, a.set) for n in names])
    for name, o in res:
        m = metrics(o)
        print(f'\n=== {name} ===\n  protocol: {kc.PRESETS[name][0]}\n  paper:    {kc.PRESETS[name][2]}\n  model:')
        print(format_metrics(m))
        fig = plt.figure(figsize=(13, 9), constrained_layout=True)
        plot_cell(fig, o, name)
        fn = os.path.join(a.out, name.split(':')[0].replace(' ', '_').replace('-', '_') + '.png')
        fig.savefig(fn, dpi=110); plt.close(fig)
        print(f'  figure: {fn}')


if __name__ == '__main__':
    main()
