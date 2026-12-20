"""Tests for ola2027/analyze.py on synthetic campaigns (no real outcomes).

Run: python -B -m unittest ola2027/test_analysis.py
"""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

VARIANTS = analyze.VARIANTS
FIELDS = ('file', 'index', 'policy', 'seed', 'best_fitness', 'known_optimum',
          'gap_pct', 'evaluations', 'generations', 'changes', 'elapsed_s', 'trace')


def simulate(variant, seed, family, generations, quality=0):
    """Trace that follows the controller rules of run_ola_2027.sh."""
    rng = np.random.default_rng(1000 * family + seed)
    mode = 'explore' if variant == 'vanilla_exploration' else 'exploit'
    vanilla = variant.startswith('vanilla_')
    keys = ('D1_vs_ramp', 'D2_vs_const', 'delta', 'theta_c', 'theta_r', 'theta_delta')
    out = {k: np.full(generations, np.nan) for k in keys + ('trigger_streak',)}
    ready, fire, changed = (np.zeros(generations, bool) for _ in range(3))
    nil = np.zeros(generations, int)
    f, modes, best = [], [], 100.0
    n = no_improve = streak = 0
    for g in range(generations):
        modes.append(mode)
        if rng.random() < (0.3 if g < 30 else 0.02 + 0.01 * quality):
            best += 1.0
            improved = True
        else:
            improved = False
        f.append(best)
        no_improve = 0 if n == 0 or improved else no_improve + 1
        n += 1
        nil[g] = no_improve
        if n < 40:
            continue
        ready[g] = True
        vals = rng.random(6)
        for k, v in zip(keys, vals):
            out[k][g] = v
        eligible = no_improve >= 15 and vals[1] <= vals[3]
        ramp = vals[0] >= vals[4] or vals[2] >= vals[5]
        cond = eligible if variant == 'counter_gain' else eligible and ramp
        streak = streak + 1 if cond else 0
        out['trigger_streak'][g] = streak
        fire[g] = streak >= 8
        if vanilla:
            continue
        new = ('explore' if fire[g] else 'exploit') if mode == 'exploit' else \
            ('exploit' if no_improve < 15 else 'explore')
        if new != mode:
            mode, changed[g] = new, True
            n = no_improve = streak = 0
    return dict(f_star=np.array(f), mode_used=np.array(modes), ready=ready, fire=fire,
                changed=changed, no_improve_len=nil, **out)


def make_campaign(root, families=(1, 2), seeds=3, generations=150, edit=None):
    rows = []
    for family in families:
        for seed in range(1, seeds + 1):
            for variant in VARIANTS:
                quality = 3 if variant == 'binary_complex' else 0
                t = simulate(variant, seed, family, generations, quality)
                name = f'mknapcb{family}_inst_00_{variant}_s{seed:02d}.npz'
                ref = 1000.0
                data = dict(seed=seed, family=family, index=0, variant=variant,
                            band=0 if variant == 'diagonal' else 4, reference=ref,
                            evaluations=30 + 120 * np.arange(1, generations + 1), **t)
                if edit:
                    edit(name, data)
                np.savez_compressed(root / name, **data)
                f = t['f_star'][-1]
                rows.append({'file': f'mknapcb{family}.txt', 'index': 0, 'policy': variant,
                             'seed': seed, 'best_fitness': f, 'known_optimum': ref,
                             'gap_pct': 100 * (ref - f) / ref,
                             'evaluations': 30 + 120 * generations,
                             'generations': generations, 'changes': int(t['changed'].sum()),
                             'elapsed_s': 1.0, 'trace': name})
    return rows


def write_rows(root, rows):
    with (root / 'runs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


class StatisticsTest(unittest.TestCase):
    def test_exact_signed_rank_all_positive(self):
        r = analyze.signed_rank([1, 2, 3, 4, 5])
        self.assertEqual((r['n_nonzero'], r['t_plus'], r['t_minus']), (5, 15.0, 0.0))
        self.assertAlmostEqual(r['p_exact'], 2 / 32)
        self.assertEqual(r['effect_rb'], 1.0)

    def test_zeros_discarded_and_midranks(self):
        r = analyze.signed_rank([0, 0, 1, 2])
        self.assertEqual(r['n_nonzero'], 2)
        self.assertAlmostEqual(r['p_exact'], 0.5)
        r = analyze.signed_rank([1, 1, -2])
        self.assertEqual((r['t_plus'], r['t_minus']), (3.0, 3.0))
        self.assertEqual((r['p_exact'], r['effect_rb']), (1.0, 0.0))
        r = analyze.signed_rank([-1, -2, -2, -3])
        self.assertEqual((r['t_plus'], r['t_minus'], r['effect_rb']), (0.0, 10.0, -1.0))
        self.assertAlmostEqual(r['p_exact'], 2 / 16)

    def test_all_zero_differences(self):
        r = analyze.signed_rank([0, 0, 0])
        self.assertEqual((r['n_nonzero'], r['p_exact'], r['effect_rb']), (0, 1.0, 0.0))

    def test_holm(self):
        np.testing.assert_allclose(analyze.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(analyze.holm([0.5, 0.9]), [1.0, 1.0])

    def test_stretch_entry_timing(self):
        # Counter-only streak reaches 8 at g=10; ramp vetoes g=5, observed entry at g=14.
        g = 16
        eligible = np.zeros(g, bool)
        eligible[3:15] = True
        ramp = np.ones(g, bool)
        ramp[5] = False
        mode = np.array(['exploit'] * 15 + ['explore'])
        changed = np.zeros(g, bool)
        changed[14] = True
        ready = np.ones(g, bool)
        s = analyze.stretches(mode, changed, ready, eligible, ramp)
        self.assertEqual(s, [{'start': 0, 'end': 14, 'entered': True, 'vetoes': 1,
                              'counter_entry': 10, 'effective': True, 'delay': 4}])


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.inp, self.out = self.tmp / 'in', self.tmp / 'out'
        self.inp.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def cli(self, *extra, design=True):
        args = [sys.executable, '-B', str(HERE / 'analyze.py'), str(self.inp), str(self.out)]
        if design:
            args += ['--families', '1,2', '--seeds', '3', '--generations', '150']
        return subprocess.run(args + list(extra), capture_output=True, text=True)

    def test_valid_campaign_outputs(self):
        write_rows(self.inp, make_campaign(self.inp))
        p = self.cli()
        self.assertEqual((p.returncode, p.stderr), (0, ''))
        self.assertIn('validated 30 runs', p.stdout)
        names = sorted(x.name for x in self.out.iterdir())
        self.assertEqual(names, ['comparisons.csv', 'decision_summary.csv', 'decisions.csv',
                                 'diagnostics.csv', 'manifest.csv', 'run_metrics.csv',
                                 'summary.csv'])
        comp = read(self.out / 'comparisons.csv')
        self.assertEqual(len(comp), 2 * 2 * 4)
        for endpoint in ('final_gap', 'auc_gap'):
            fam = [r for r in comp if r['endpoint'] == endpoint]
            p_raw = [float(r['p_exact']) for r in fam]
            np.testing.assert_allclose([float(r['p_holm']) for r in fam], analyze.holm(p_raw))
        summary = read(self.out / 'summary.csv')
        self.assertEqual(len(summary), 10)
        run = read(self.out / 'run_metrics.csv')
        self.assertEqual(len(run), 30)
        diag = read(self.out / 'diagnostics.csv')
        cg = [r for r in diag if r['variant'] == 'counter_gain']
        self.assertTrue(all(r['effective_veto_stretches'] == '0' for r in cg))
        self.assertTrue(all(r['ramp_in_decision'] == '0' for r in cg))
        dec = read(self.out / 'decisions.csv')
        self.assertEqual(len(dec), 2 * 3 * 4)
        self.assertEqual(len(read(self.out / 'decision_summary.csv')), 8)

    def test_effect_sign_follows_adaptive_advantage(self):
        write_rows(self.inp, make_campaign(self.inp))
        self.assertEqual(self.cli().returncode, 0)
        gap = {(r['instance'], r['variant']): float(r['gap_mean'])
               for r in read(self.out / 'summary.csv')}
        for r in read(self.out / 'comparisons.csv'):
            if r['endpoint'] == 'final_gap':
                better = gap[(r['instance'], r['alternative'])] - gap[(r['instance'], 'binary_complex')]
                self.assertAlmostEqual(float(r['mean_diff']), better)
                self.assertEqual(float(r['effect_rb']) > 0,
                                 int(r['adaptive_better']) > int(r['alternative_better']))

    def assert_rejected(self, rows, message, **kw):
        write_rows(self.inp, rows)
        p = self.cli(**kw)
        self.assertEqual(p.returncode, 1)
        self.assertEqual(p.stdout, '')
        self.assertIn(message, p.stderr)
        self.assertFalse(self.out.exists())

    def test_default_design_expects_1395(self):
        self.assert_rejected(make_campaign(self.inp), 'expected 1395 runs, found 30',
                             design=False)

    def test_missing_and_duplicate_runs(self):
        rows = make_campaign(self.inp)
        self.assert_rejected(rows[:-1] + [rows[0]], 'duplicate run')
        self.assert_rejected(rows[:-1], 'expected 30 runs, found 29')

    def test_reference_and_trace_integrity(self):
        rows = make_campaign(self.inp)
        rows[3]['known_optimum'] = 999.0
        self.assert_rejected(rows, 'reference')
        rows = make_campaign(self.inp)
        rows[4]['changes'] = int(rows[4]['changes']) + 1
        self.assert_rejected(rows, 'changes')

        def bad_streak(name, data):
            if name == 'mknapcb1_inst_00_diagonal_s01.npz':
                data['changed'][-1] = not data['changed'][-1]
        self.assert_rejected(make_campaign(self.inp, edit=bad_streak), 'changed')

        def short(name, data):
            if name == 'mknapcb2_inst_00_counter_gain_s02.npz':
                data['f_star'] = data['f_star'][:-1]
        self.assert_rejected(make_campaign(self.inp, edit=short), 'length')

    def test_generations_and_evaluations(self):
        rows = make_campaign(self.inp)
        rows[0]['evaluations'] = 1
        self.assert_rejected(rows, 'evaluations')
        rows = make_campaign(self.inp)
        rows[0]['generations'] = 149
        self.assert_rejected(rows, 'generations')

    def test_existing_output_is_not_overwritten(self):
        write_rows(self.inp, make_campaign(self.inp))
        self.out.mkdir()
        (self.out / 'keep.txt').write_text('x')
        p = self.cli()
        self.assertEqual(p.returncode, 1)
        self.assertIn('not empty', p.stderr)
        self.assertEqual([x.name for x in self.out.iterdir()], ['keep.txt'])

    def test_usage(self):
        p = subprocess.run([sys.executable, '-B', str(HERE / 'analyze.py')],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn('usage', p.stderr)


if __name__ == '__main__':
    unittest.main()
