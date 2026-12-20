"""Split one recorded GWO-DE temporal diagnostics run into two slide-ready figures.

Figure 1 (``diagnostico_trayectoria``): best fitness with the active profile,
plus the rising and flat windows compared against the ramp and constant patterns.
Figure 2 (``diagnostico_decision``): DDTW distances with thresholds, the relative
indicator Delta with its threshold, and the controller decision over time.

Reads ``temporal_series.npz`` and ``temporal_metadata.json`` written by
``gwo_de_dtw.plots.temporal``; never re-runs the optimizer.

Usage:
    python figuras/split_temporal_diagnostics.py --scan RESULTS_ROOT
    python figuras/split_temporal_diagnostics.py RUN_DIR OUTPUT_DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

COLOR_EXPLOIT = '#9ecae1'
COLOR_EXPLORE = '#fdd0a2'
COLOR_RAMP = '#0072B2'
COLOR_CONST = '#D55E00'
COLOR_DELTA = '#009E73'


def load_run(run_dir: Path) -> tuple[dict, dict]:
    data = dict(np.load(run_dir / 'temporal_series.npz'))
    meta = json.loads((run_dir / 'temporal_metadata.json').read_text(encoding='utf-8'))
    return data, meta


def segments(values: np.ndarray):
    """Yield (value, start_t, end_t) runs of a piecewise-constant 0/1 series (1-based t)."""
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            yield int(values[start]), start + 1, i
            start = i


def readability_score(data: dict) -> dict:
    """Heuristic: a few visible switches, improvement after switching, finite Delta."""
    s = data['s']
    switches = int(np.sum(np.diff(s) != 0))
    f = data['f_star']
    gains_after_switch = 0
    for value, start, end in segments(data['mode_used']):
        if start > 1 and f[min(end, len(f)) - 1] > f[start - 2]:
            gains_after_switch += 1
    finite = float(np.mean(np.isfinite(data['delta'])))
    rise_total = float(f[-1] - f[0])
    score = (min(switches, 10) * 2 + gains_after_switch * 3 + finite * 5
             - max(0, switches - 12) * 4)
    return {'switches': switches, 'gains_after_switch': gains_after_switch,
            'finite_delta': round(finite, 2), 'rise': rise_total, 'score': round(score, 1)}


def scan(root: Path, limit: int = 12) -> None:
    rows = []
    for npz in root.rglob('temporal_series.npz'):
        data, meta = load_run(npz.parent)
        info = readability_score(data)
        rows.append((info['score'], str(npz.parent.relative_to(root)), meta.get('policy'), info))
    rows.sort(reverse=True)
    for score, path, policy, info in rows[:limit]:
        print(f"{score:6.1f}  {policy:<18} switches={info['switches']:<3} "
              f"gains={info['gains_after_switch']:<3} delta_ok={info['finite_delta']}  {path}")


def shade_profiles(ax, mode_used: np.ndarray) -> None:
    for value, start, end in segments(mode_used):
        ax.axvspan(start - .5, end + .5, color=COLOR_EXPLORE if value else COLOR_EXPLOIT,
                   alpha=.55, linewidth=0, zorder=0)


def select_windows(data: dict):
    ready = data['ready'].astype(bool)
    rise = data['X'][:, -1] - data['X'][:, 0]
    rising = np.flatnonzero(ready & (rise > 0) & (data['mode_used'] == 0))
    if not rising.size:
        rising = np.flatnonzero(ready & (rise > 0))
    flat = ready & (rise == 0) & (data['mode_used'] == 1)
    if not flat.any():
        flat = ready & (rise == 0)
    best, start = [], None
    for i, value in enumerate(list(flat) + [False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            if i - start > len(best):
                best = list(range(start, i))
            start = None
    ramp_rise = data['R'][:, -1] - data['R'][:, 0]
    progress = (int(rising[np.argmin(np.abs(rise[rising] - ramp_rise[rising]))])
                if rising.size else None)
    return progress, (best[len(best) // 2] if best else None)


def figure_trajectory(data: dict, meta: dict, plt):
    t = data['t']
    width = meta['monitor_config']['window']
    fig = plt.figure(figsize=(12, 6.4), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    ax_a = fig.add_subplot(grid[0, :])
    ax_r = fig.add_subplot(grid[1, 0])
    ax_f = fig.add_subplot(grid[1, 1], sharey=ax_r)

    shade_profiles(ax_a, data['mode_used'])
    ax_a.step(t, data['f_star'], where='mid', color='black', lw=1.4)
    ax_a.set(title='(a) Mejor fitness y perfil activo', ylabel='Mejor fitness',
             xlabel='Generación', xlim=(.5, len(t) + .5))
    from matplotlib.patches import Patch
    ax_a.legend(handles=[Patch(color=COLOR_EXPLOIT, alpha=.55, label='Explotación'),
                         Patch(color=COLOR_EXPLORE, alpha=.55, label='Exploración')],
                loc='lower right', frameon=False)

    selected = select_windows(data)
    titles = ('(b) Ventana ascendente', '(c) Ventana plana')
    for ax, idx, title, edge in zip((ax_r, ax_f), selected, titles, (COLOR_RAMP, COLOR_CONST)):
        ax.set(title=title, xlabel='Generación')
        if idx is None:
            ax.text(.5, .5, 'Sin ventana elegible', transform=ax.transAxes, ha='center')
            continue
        xs = np.arange(idx - width + 2, idx + 2)
        ax_a.axvspan(xs[0], xs[-1], facecolor='none', edgecolor=edge, linewidth=1.8, zorder=4)
        for key, label, style, color in (('X', 'Observada', '-', '#1a1a1a'),
                                         ('R', 'Patrón rampa', '-', COLOR_RAMP),
                                         ('C', 'Patrón constante', '--', COLOR_CONST)):
            y = data[key][idx] - data[key][idx, 0]
            ax.plot(xs, y, style, color=color, label=label, lw=1.6,
                    drawstyle='steps-pre' if key == 'X' else 'default')
    ax_r.set_ylabel('Cambio desde el inicio de la ventana')
    ax_f.tick_params(labelleft=False)
    ax_f.legend(loc='upper left', frameon=False)
    return fig


def figure_decision(data: dict, meta: dict, plt, clip_percentile: float = 92.):
    t = data['t']
    adaptive = data['adaptive_threshold'].astype(bool)
    fig = plt.figure(figsize=(12, 6.4), layout='constrained')
    grid = fig.add_gridspec(3, 1, height_ratios=[1.2, 1, .55])
    ax_c = fig.add_subplot(grid[0])
    ax_d = fig.add_subplot(grid[1], sharex=ax_c)
    ax_s = fig.add_subplot(grid[2], sharex=ax_c)

    for key, label, color, style in (('D_R', r'$D_R$ (vs. rampa)', COLOR_RAMP, '-'),
                                     ('theta_R', r'$\theta_R$', COLOR_RAMP, '--'),
                                     ('D_C', r'$D_C$ (vs. constante)', COLOR_CONST, '-'),
                                     ('theta_C', r'$\theta_C$', COLOR_CONST, '--')):
        valid = np.isfinite(data[key]) & adaptive
        ax_c.plot(t[valid], data[key][valid], style, color=color, label=label, lw=1.5)
    signal = 'DDTW' if meta['monitor_config'].get('use_ddtw') else 'DTW'
    ax_c.set(title='(a) Distancias y umbrales', ylabel=f'Distancia {signal}')
    # The first adaptive block starts from a warm-up spike that would flatten
    # every later excursion; clip the axis so the later dynamics stay visible.
    plotted = np.concatenate([data[k][np.isfinite(data[k]) & adaptive]
                              for k in ('D_R', 'theta_R', 'D_C', 'theta_C')])
    if plotted.size:
        cap = float(np.percentile(plotted, clip_percentile))
        if plotted.max() > 1.5 * cap:
            ax_c.set_ylim(-.03 * cap, 1.25 * cap)
    ax_c.legend(ncol=4, frameon=False, loc='upper right')
    ax_c.tick_params(labelbottom=False)

    for key, label, style in (('delta', r'$\Delta = D_R - D_C$', '-'),
                              ('theta_delta', r'Umbral $\theta_\Delta$', '--')):
        valid = np.isfinite(data[key]) & adaptive
        ax_d.plot(t[valid], data[key][valid], style, color=COLOR_DELTA, label=label, lw=1.5)
    ax_d.set(title='(b) Indicador relativo', ylabel=r'$\Delta$')
    ax_d.legend(frameon=False, loc='lower right')
    ax_d.tick_params(labelbottom=False)

    shade_profiles(ax_s, data['mode_used'])
    ax_s.step(t, data['s'], where='post', color='black', lw=1.6)
    ax_s.set(title='(c) Decisión del controlador', yticks=[0, 1],
             yticklabels=['Explotar', 'Explorar'], ylim=(-.25, 1.35),
             xlabel='Generación', xlim=(.5, len(t) + .5))
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('run_dir', type=Path, help='best_run folder, or results root with --scan')
    parser.add_argument('output_dir', type=Path, nargs='?')
    parser.add_argument('--scan', action='store_true', help='rank runs by readability and exit')
    parser.add_argument('--prefix', default='diagnostico')
    args = parser.parse_args(argv)
    if args.scan:
        scan(args.run_dir)
        return 0
    if args.output_dir is None:
        parser.error('output_dir is required without --scan')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data, meta = load_run(args.run_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'font.size': 12, 'axes.titlesize': 13, 'axes.titlelocation': 'left'}):
        for name, builder in (('trayectoria', figure_trajectory), ('decision', figure_decision)):
            fig = builder(data, meta, plt)
            for ext in ('png', 'pdf'):
                path = args.output_dir / f'{args.prefix}_{name}.{ext}'
                fig.savefig(path, dpi=200)
                print(path)
            plt.close(fig)
    return 0


if __name__ == '__main__':
    sys.exit(main())
