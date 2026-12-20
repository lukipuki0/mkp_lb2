# OLA 2027 campaign analysis

`analyze.py` validates the output of `run_ola_2027.sh` (job 27298) and writes CSV tables for the manuscript. It reads only `runs.csv` and the NPZ traces, uses numpy and the standard library, and runs no optimization. Spec: `odd/tasks/ola-2027.md`, S3.

```
python -B ola2027/analyze.py resultados/ola_2027_27298 OUTPUT_DIR
python -B -m unittest ola2027/test_analysis.py
```

The final local download is `out/ola_27298/` (raw data not committed); pass a fresh destination, not the existing `ola2027/results/`. On Oceano the source directory is `/work/lucas.erazo/mkp_lb2/resultados/ola_2027_27298`. The local and remote `runs.csv` SHA-256 is `97eb366d5f2515d8ff5901062e5e125ba046b8530ecf48dfea73e5043109eec9`. The manuscript uses `summary.csv` for Tables 2, 3 and 5, `diagnostics.csv` and `decision_summary.csv` for Table 4, and `comparisons.csv` for Tables 6 and 7. The example plots reproduce the archived seed 26 from campaign 22349, not an aggregate over seeds.

Compile from `ola2027/` with `latexmk -pdf -interaction=nonstopmode -halt-on-error ola2027.tex`.

The defaults (`--families 1,...,9 --seeds 31 --generations 1000`) are the campaign design. The options exist so the tests can run on small synthetic campaigns.

## Validation

All checks run before any output is written. A failure prints the problems to stderr, exits with 1 and leaves `OUTPUT_DIR` untouched. A non-empty `OUTPUT_DIR` is refused.

- `runs.csv` contains exactly the expected runs (1395 by default: 9 `inst_00` instances, seeds 1 to 31, 5 variants), with no duplicates or unexpected keys, so every seed is paired across the five variants.
- Each row names its own trace (`mknapcbF_inst_00_VARIANT_sSS.npz`). The trace metadata (seed, family, index, variant) matches the row.
- `generations` is 1000 and `evaluations` is 30 + 120 x 1000. The per-generation evaluation series is 30 + 120 t for t = 1,...,1000. NPZ `f_star` holds the best-so-far series; `reference` holds the paper�s f*.
- The reference is positive, equal in row and trace, and identical across the runs of one instance.
- `best_fitness` equals the last best-so-far value, `gap_pct` matches it, and the best-so-far series never decreases.
- `band` is 0 for `diagonal` and 4 otherwise.
- The controller bookkeeping is replayed from the stored fields: `ready` holds from the 40th observation after each monitor reset (a reset follows every profile change), `trigger_streak` and `fire` match the persistence rule (patience 8, streak reset when the condition fails), `changed` matches the decision rule (exploit to explore on `fire`, explore to exploit when `no_improve_len < 15`), the mode changes only after a `changed` flag, vanilla variants never change, and `changes` equals the number of `changed` flags.

## Endpoints

With reference R and best-so-far f_t after generation t = 1, ..., T (T = 1000):

- final gap: 100 (R - f_T) / R.
- normalized gap AUC: (1/T) sum_t 100 (R - f_t) / R, the mean gap over the 1000 post-generation observations. It is in gap percentage points.
- best profit: the largest final f_T over the 31 seeds.
- changes: number of profile changes in a run (both directions); entries: changes from exploitation to exploration.

## Paired comparisons

The comparisons were fixed before outcomes were examined: the adaptive controller (`binary_complex`) against each of `counter_gain`, `diagonal`, `vanilla_exploitation` and `vanilla_exploration`, on each of the 9 instances. That gives 36 two-sided tests per endpoint (final gap, AUC).

For seed i the difference is d_i = endpoint(alternative) - endpoint(adaptive), so d_i > 0 means the adaptive controller reached a lower gap. Differences are computed from integer profits (f_T, or the sum of f_t), which makes zeros and ties exact. Scaling to gap points does not change ranks.

- Exact Wilcoxon signed-rank test. Zero differences are discarded. Ties in |d| receive midranks. The null distribution of T+ is enumerated exactly by dynamic programming over independent random signs (doubled midranks keep it on integers). The two-sided p-value is the probability of |T+ - E| >= |t+ - E|, with E half the rank sum. When every difference is zero, p = 1.
- Effect size: matched-pairs rank-biserial correlation r = (T+ - T-) / (T+ + T-), in [-1, 1], positive when the adaptive controller is better; 0 when all differences are zero.
- Holm correction within each endpoint family of 36 tests, separately for final gap and AUC.

## Ramp criterion diagnostics

On a ready observation the monitor computes three conditions: plateau (`no_improve_len >= 15`), constant (`D2_vs_const <= theta_c`) and ramp (`D1_vs_ramp >= theta_r` or `delta >= theta_delta`). The counter condition is plateau and constant. `binary_complex` and `diagonal` require the ramp too; `counter_gain` ignores it.

An exploitation stretch is a maximal block of consecutive generations run in exploitation. It begins at generation 0 or right after a change, when the monitor is fresh, and ends with an entry into exploration or with the end of the run (censored).

- Instantaneous veto: a ready observation inside an exploitation stretch where the counter condition holds and the ramp condition fails. It is an observed veto only for `ramp_in_decision = 1`. For the other variants the same count is a diagnostic of what the ramp would have said, because the ramp did not decide.
- Counter-only entry: the first generation of the stretch at which the counter condition has held on `PATIENCE = 8` consecutive ready observations, with the streak reset at the stretch start and whenever the counter condition fails.
- Effective veto stretch: the counter-only entry exists and comes before the observed entry, or the stretch is censored. The entry delay is observed entry minus counter-only entry. Censored stretches have no delay. An instantaneous veto followed by a failure of the counter condition before the counter streak reaches 8 does not delay the entry and is therefore not effective.

Only the first counter-only entry of a stretch is reported. After that point the counterfactual run would follow a different trajectory, which the trace does not contain. For `counter_gain` the counter-only and observed entries coincide, so it has no effective veto stretches.

Differences in decisions between the adaptive controller and an ablation are measured separately, on the paired trajectories of the same seed: the first generation where the modes differ, the share of generations with different modes, the first generation where best-so-far values differ, and the change counts and first entries of both runs. These differences combine the effect of the decision rule with everything that diverges after the first different decision, so they are not counts of vetoes.

## Output files

| File | One row per | Columns |
|---|---|---|
| `manifest.csv` | analysis | runs, families, seeds, generations, adaptive, alternatives, tests_per_endpoint |
| `run_metrics.csv` | run | instance, variant, seed, reference, best_fitness, final_gap, auc_gap, changes, entries, first_entry, exploit_generations, exploit_ready_obs, counter_eligible_obs, ramp_false_eligible_obs, exploit_stretches, effective_veto_stretches, censored_veto_stretches, entry_delay_sum |
| `summary.csv` | instance x variant | instance, variant, n, reference, gap_mean, gap_sd, best_profit, auc_mean, auc_sd, changes_mean, changes_sd, entries_mean |
| `diagnostics.csv` | instance x variant | instance, variant, ramp_in_decision, exploit_ready_obs, counter_eligible_obs, ramp_false_eligible_obs, veto_rate, exploit_stretches, effective_veto_stretches, censored_veto_stretches, mean_entry_delay |
| `comparisons.csv` | endpoint x instance x alternative | endpoint, instance, alternative, n_pairs, adaptive_better, alternative_better, ties, mean_diff, median_diff, n_nonzero, t_plus, t_minus, p_exact, effect_rb, p_holm |
| `decisions.csv` | instance x alternative x seed | instance, alternative, seed, first_mode_divergence, mode_disagreement, first_fitness_divergence, changes_adaptive, changes_alternative, first_entry_adaptive, first_entry_alternative, final_gap_diff |
| `decision_summary.csv` | instance x alternative | instance, alternative, seeds_with_mode_divergence, median_first_mode_divergence, mean_mode_disagreement, mean_change_diff |

Generation indices in the output CSV files are zero-based (index 0 is the first post-generation sample). Standard deviations use ddof = 1. `veto_rate` is `ramp_false_eligible_obs / counter_eligible_obs`; `mean_entry_delay` averages the uncensored effective stretches. Empty cells mean undefined (no entry, no divergence, zero denominator). `mean_diff`, `median_diff` and `final_gap_diff` are alternative minus adaptive in gap points.

## Limits

- Results cover one instance (`inst_00`) per family, so they do not generalize to the other instances of each family.
- The trace includes the best-so-far series. This validator checks the decision bookkeeping but does not recompute the DTW distances.
- With 31 pairs the smallest attainable exact p-value is 2^-30; Holm over 36 tests is conservative.
- Effective vetoes are counterfactual only up to the first counter-only entry of each stretch.
