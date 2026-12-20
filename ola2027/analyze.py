"""Validate and summarise the OLA 2027 campaign (run_ola_2027.sh, job 27298).

Usage: python -B ola2027/analyze.py INPUT_DIR OUTPUT_DIR
           [--families 1,...,9] [--seeds 31] [--generations 1000]

INPUT_DIR holds runs.csv and one NPZ per run. Every check runs before any
output is written; on failure the CLI prints the problems and exits 1.
Definitions: ola2027/analysis.md. Spec: odd/tasks/ola-2027.md (S3).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ADAPTIVE = 'binary_complex'
ALTERNATIVES = ('counter_gain', 'diagonal', 'vanilla_exploitation', 'vanilla_exploration')
VARIANTS = (ADAPTIVE,) + ALTERNATIVES
RAMP_IN_DECISION = {ADAPTIVE, 'diagonal'}
WINDOW, PLATEAU, PATIENCE, POP, OFFSPRING = 40, 15, 8, 30, 120


class Invalid(Exception):
    pass


def signed_rank(d):
    """Exact two-sided Wilcoxon signed-rank test with midranks; zeros discarded."""
    d = np.asarray(d, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return dict(n_nonzero=0, t_plus=0.0, t_minus=0.0, p_exact=1.0, effect_rb=0.0)
    a = np.abs(d)
    order = np.argsort(a, kind='stable')
    ranks2 = np.empty(n, int)  # doubled midranks are integers
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks2[order[i:j + 1]] = i + j + 2
        i = j + 1
    total = int(ranks2.sum())
    counts = np.zeros(total + 1, np.int64)
    counts[0] = 1
    for r in ranks2:  # each rank enters T+ with a random sign
        shifted = counts.copy()
        shifted[r:] += counts[:-r]
        counts = shifted
    obs = int(ranks2[d > 0].sum())
    s = np.arange(total + 1)
    extreme = np.abs(2 * s - total) >= abs(2 * obs - total)
    p = min(1.0, float(counts[extreme].sum()) / 2.0 ** n)
    t_plus, t_minus = obs / 2, (total - obs) / 2
    return dict(n_nonzero=n, t_plus=t_plus, t_minus=t_minus, p_exact=p,
                effect_rb=(t_plus - t_minus) / (t_plus + t_minus))


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for k, i in enumerate(np.argsort(p, kind='stable')):
        running = max(running, min(1.0, (m - k) * p[i]))
        adjusted[i] = running
    return adjusted


def stretches(mode, changed, ready, eligible, ramp):
    """Entry timing on each observed exploitation stretch (see analysis.md)."""
    out, g, n = [], 0, len(mode)
    while g < n:
        if mode[g] != 'exploit':
            g += 1
            continue
        start = g
        while g + 1 < n and mode[g + 1] == 'exploit' and not changed[g]:
            g += 1
        end, entered = g, bool(changed[g])
        streak, counter_entry, vetoes = 0, None, 0
        for t in range(start, end + 1):
            hit = ready[t] and eligible[t]
            vetoes += int(hit and not ramp[t])
            streak = streak + 1 if hit else 0
            if counter_entry is None and streak >= PATIENCE:
                counter_entry = t
        effective = counter_entry is not None and (not entered or counter_entry < end)
        out.append(dict(start=start, end=end, entered=entered, vetoes=vetoes,
                        counter_entry=counter_entry, effective=effective,
                        delay=end - counter_entry if effective else None))
        g += 1
    return out


def check_trace(z, variant, generations, problems, name):
    """Replay the controller bookkeeping from the stored monitor fields."""
    keys = ('f_star', 'mode_used', 'ready', 'fire', 'changed', 'no_improve_len',
            'trigger_streak', 'D1_vs_ramp', 'D2_vs_const', 'delta', 'theta_c',
            'theta_r', 'theta_delta', 'evaluations')
    if any(len(z[k]) != generations for k in keys):
        raise Invalid(f'{name}: trace length differs from {generations}')
    f, mode, ready, fire, changed = (z[k] for k in keys[:5])
    if np.any(np.diff(f) < 0):
        problems.append(f'{name}: best-so-far decreases')
    if not np.array_equal(z['evaluations'], POP + OFFSPRING * np.arange(1, generations + 1)):
        problems.append(f'{name}: evaluations series')
    if int(z['band']) != (0 if variant == 'diagonal' else 4):
        problems.append(f'{name}: band')
    with np.errstate(invalid='ignore'):
        eligible = (z['no_improve_len'] >= PLATEAU) & (z['D2_vs_const'] <= z['theta_c'])
        ramp = (z['D1_vs_ramp'] >= z['theta_r']) | (z['delta'] >= z['theta_delta'])
    vanilla = variant.startswith('vanilla_')
    current, n, streak = mode[0], 0, 0
    if current != ('explore' if variant == 'vanilla_exploration' else 'exploit'):
        problems.append(f'{name}: initial mode {current}')
    for g in range(generations):
        if mode[g] != current:
            problems.append(f'{name}: mode switches without changed at generation {g}')
            break
        n += 1
        if bool(ready[g]) != (n >= WINDOW):
            problems.append(f'{name}: ready inconsistent with window reset at generation {g}')
            break
        expected = False
        if ready[g]:
            cond = eligible[g] and (variant == 'counter_gain' or ramp[g])
            streak = streak + 1 if cond else 0
            if z['trigger_streak'][g] != streak or bool(fire[g]) != (streak >= PATIENCE):
                problems.append(f'{name}: trigger streak or fire at generation {g}')
                break
            if not vanilla:
                expected = bool(fire[g]) if current == 'exploit' else \
                    z['no_improve_len'][g] < PLATEAU
        if bool(changed[g]) != expected:
            problems.append(f'{name}: changed inconsistent with decision rule at generation {g}')
            break
        if expected:
            current = 'explore' if current == 'exploit' else 'exploit'
            n = streak = 0
    return eligible, ramp


def load(inp, families, seeds, generations):
    path = inp / 'runs.csv'
    if not path.is_file():
        raise Invalid(f'missing {path}')
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(f, s, v) for f in families for s in range(1, seeds + 1) for v in VARIANTS}
    if len(rows) != len(expected):
        raise Invalid(f'expected {len(expected)} runs, found {len(rows)}')
    runs, problems, refs = {}, [], {}
    for row in rows:
        try:
            family = int(row['file'].removeprefix('mknapcb').removesuffix('.txt'))
            key = (family, int(row['seed']), row['policy'])
        except (KeyError, ValueError):
            raise Invalid(f'unreadable row: {row}')
        if key in runs:
            raise Invalid(f'duplicate run {key}')
        if key not in expected or row['index'] != '0':
            raise Invalid(f'unexpected run {key} index {row["index"]}')
        name = f'mknapcb{family}_inst_00_{key[2]}_s{key[1]:02d}.npz'
        if row['trace'] != name or not (inp / name).is_file():
            raise Invalid(f'{key}: missing or misnamed trace {row["trace"]}')
        if int(row['generations']) != generations:
            problems.append(f'{name}: generations {row["generations"]}')
        if int(row['evaluations']) != POP + OFFSPRING * generations:
            problems.append(f'{name}: evaluations {row["evaluations"]}')
        with np.load(inp / name) as npz:
            z = {k: npz[k] for k in npz.files}
        ref = float(row['known_optimum'])
        if (int(z['seed']), int(z['family']), int(z['index']), str(z['variant'])) != \
                (key[1], family, 0, key[2]):
            problems.append(f'{name}: trace metadata')
        if ref <= 0 or float(z['reference']) != ref or refs.setdefault(family, ref) != ref:
            problems.append(f'{name}: reference {ref}')
        eligible, ramp = check_trace(z, key[2], generations, problems, name)
        best = float(row['best_fitness'])
        if best != z['f_star'][-1] or not np.isclose(float(row['gap_pct']),
                                                     100 * (ref - best) / ref):
            problems.append(f'{name}: best fitness or gap_pct')
        if int(row['changes']) != int(z['changed'].sum()):
            problems.append(f'{name}: changes {row["changes"]} != changed flags')
        runs[key] = dict(z=z, ref=ref, eligible=eligible, ramp=ramp)
    if problems:
        raise Invalid('\n'.join(problems[:50]))
    return runs


def run_metrics(family, seed, variant, r):
    z, ref = r['z'], r['ref']
    f, mode = z['f_star'], z['mode_used']
    s = stretches(mode, z['changed'], z['ready'], r['eligible'], r['ramp'])
    entries = [x['end'] for x in s if x['entered']]
    exploit = (mode == 'exploit') & z['ready']
    eligible = exploit & r['eligible']
    effective = [x for x in s if x['effective']]
    return dict(
        instance=f'mknapcb{family}_inst_00', variant=variant, seed=seed, reference=ref,
        best_fitness=f[-1], final_gap=100 * (ref - f[-1]) / ref,
        auc_gap=100 * (ref * len(f) - f.sum()) / (ref * len(f)),
        changes=int(z['changed'].sum()), entries=len(entries),
        first_entry=entries[0] if entries else '',
        exploit_generations=int((mode == 'exploit').sum()),
        exploit_ready_obs=int(exploit.sum()), counter_eligible_obs=int(eligible.sum()),
        ramp_false_eligible_obs=int((eligible & ~r['ramp']).sum()),
        exploit_stretches=len(s), effective_veto_stretches=len(effective),
        censored_veto_stretches=sum(not x['entered'] for x in effective),
        entry_delay_sum=sum(x['delay'] for x in effective if x['entered']))


def write(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def stat(values):
    v = np.asarray(values, float)
    return v.mean(), v.std(ddof=1) if len(v) > 1 else float('nan')


def analyse(runs, families, seeds):
    metrics = {k: run_metrics(*k, r) for k, r in sorted(runs.items())}
    summary, diagnostics, comparisons, decisions, decision_summary = [], [], [], [], []
    for family in families:
        inst = f'mknapcb{family}_inst_00'
        for v in VARIANTS:
            m = [metrics[(family, s, v)] for s in range(1, seeds + 1)]
            col = lambda k: [x[k] for x in m]  # noqa: E731
            gap, gsd = stat(col('final_gap'))
            auc, asd = stat(col('auc_gap'))
            ch, csd = stat(col('changes'))
            summary.append(dict(instance=inst, variant=v, n=len(m), reference=m[0]['reference'],
                                gap_mean=gap, gap_sd=gsd, best_profit=max(col('best_fitness')),
                                auc_mean=auc, auc_sd=asd, changes_mean=ch, changes_sd=csd,
                                entries_mean=np.mean(col('entries'))))
            elig, veto = sum(col('counter_eligible_obs')), sum(col('ramp_false_eligible_obs'))
            eff = sum(col('effective_veto_stretches'))
            cens = sum(col('censored_veto_stretches'))
            diagnostics.append(dict(
                instance=inst, variant=v, ramp_in_decision=int(v in RAMP_IN_DECISION),
                exploit_ready_obs=sum(col('exploit_ready_obs')), counter_eligible_obs=elig,
                ramp_false_eligible_obs=veto, veto_rate=veto / elig if elig else '',
                exploit_stretches=sum(col('exploit_stretches')),
                effective_veto_stretches=eff, censored_veto_stretches=cens,
                mean_entry_delay=sum(col('entry_delay_sum')) / (eff - cens) if eff > cens else ''))
        for alt in ALTERNATIVES:
            pairs = [(runs[(family, s, ADAPTIVE)]['z'], runs[(family, s, alt)]['z'], s)
                     for s in range(1, seeds + 1)]
            ref = runs[(family, 1, ADAPTIVE)]['ref']
            for endpoint, num, scale in (
                    ('final_gap', lambda z: z['f_star'][-1], 100 / ref),
                    ('auc_gap', lambda z: z['f_star'].sum(), 100 / (ref * len(pairs[0][0]['f_star'])))):
                d = np.array([num(a) - num(b) for a, b, _ in pairs])  # >0: adaptive better
                r = signed_rank(d)
                comparisons.append(dict(
                    endpoint=endpoint, instance=inst, alternative=alt, n_pairs=len(d),
                    adaptive_better=int((d > 0).sum()), alternative_better=int((d < 0).sum()),
                    ties=int((d == 0).sum()), mean_diff=d.mean() * scale,
                    median_diff=np.median(d) * scale, **r))
            rows = []
            for a, b, s in pairs:
                differ = np.flatnonzero(a['mode_used'] != b['mode_used'])
                fdiff = np.flatnonzero(a['f_star'] != b['f_star'])
                ma, mb = metrics[(family, s, ADAPTIVE)], metrics[(family, s, alt)]
                rows.append(dict(
                    instance=inst, alternative=alt, seed=s,
                    first_mode_divergence=differ[0] if len(differ) else '',
                    mode_disagreement=len(differ) / len(a['mode_used']),
                    first_fitness_divergence=fdiff[0] if len(fdiff) else '',
                    changes_adaptive=ma['changes'], changes_alternative=mb['changes'],
                    first_entry_adaptive=ma['first_entry'],
                    first_entry_alternative=mb['first_entry'],
                    final_gap_diff=mb['final_gap'] - ma['final_gap']))
            decisions += rows
            div = [r['first_mode_divergence'] for r in rows if r['first_mode_divergence'] != '']
            decision_summary.append(dict(
                instance=inst, alternative=alt, seeds_with_mode_divergence=len(div),
                median_first_mode_divergence=np.median(div) if div else '',
                mean_mode_disagreement=np.mean([r['mode_disagreement'] for r in rows]),
                mean_change_diff=np.mean([r['changes_alternative'] - r['changes_adaptive']
                                          for r in rows])))
    for endpoint in ('final_gap', 'auc_gap'):  # separate Holm families
        fam = [c for c in comparisons if c['endpoint'] == endpoint]
        for c, p in zip(fam, holm([c['p_exact'] for c in fam])):
            c['p_holm'] = p
    return dict(run_metrics=list(metrics.values()), summary=summary,
                diagnostics=diagnostics, comparisons=comparisons, decisions=decisions,
                decision_summary=decision_summary)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('input_dir', type=Path)
    ap.add_argument('output_dir', type=Path)
    ap.add_argument('--families', default='1,2,3,4,5,6,7,8,9')
    ap.add_argument('--seeds', type=int, default=31)
    ap.add_argument('--generations', type=int, default=1000)
    a = ap.parse_args(argv)
    families = [int(x) for x in a.families.split(',')]
    try:
        if a.output_dir.exists() and any(a.output_dir.iterdir()):
            raise Invalid(f'output directory is not empty: {a.output_dir}')
        runs = load(a.input_dir, families, a.seeds, a.generations)
        tables = analyse(runs, families, a.seeds)
    except Invalid as error:
        print(f'error: {error}', file=sys.stderr)
        return 1
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write(a.output_dir / f'{name}.csv', rows)
    write(a.output_dir / 'manifest.csv', [dict(
        runs=len(runs), families=a.families, seeds=a.seeds, generations=a.generations,
        adaptive=ADAPTIVE, alternatives=' '.join(ALTERNATIVES),
        tests_per_endpoint=len(families) * len(ALTERNATIVES))])
    print(f'validated {len(runs)} runs; wrote {len(tables) + 1} CSV files to {a.output_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
