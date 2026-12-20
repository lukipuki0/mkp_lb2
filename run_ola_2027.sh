#!/bin/bash
#SBATCH --job-name=ola_2027
#SBATCH --partition=CPU
#SBATCH --qos=normal
#SBATCH --nodes=2
#SBATCH --ntasks=80
#SBATCH --ntasks-per-node=40
#SBATCH --cpus-per-task=1
#SBATCH --threads-per-core=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=ola_2027_%j.log
set -euo pipefail

# Desde la raíz del repo. No se envían trabajos desde este script.
usage() {
    printf '%s\n' 'bash run_ola_2027.sh --dry-run  # validar reparto e instancias sin optimizar' \
        'bash run_ola_2027.sh --smoke    # 5 corridas cortas en un directorio temporal' \
        'sbatch run_ola_2027.sh          # 2 nodos, 80 procesos, 1395 corridas' \
        'Salida: resultados/ola_2027_<job>/runs.csv y un NPZ por corrida.'
}
mode=${1:---batch}
if (( $# > 1 )); then usage >&2; exit 2; fi
case $mode in
    --help|-h) usage; exit 0 ;;
    --dry-run|--smoke) ;;
    --batch)
        [[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ && ${SLURM_NTASKS:-} == 80 ]] || {
            usage >&2; exit 2;
        }
        cd "${SLURM_SUBMIT_DIR:?}"
        set +u
        source "${MKP_CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
        conda activate mkp_env
        set -u ;;
    *) usage >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
# Cada proceso carga Python una sola vez. Sin escrituras compartidas entre ranks.
worker=$(cat <<'PY'
import csv
import os
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from dtw_stagnation import StagnationConfig, StagnationMonitor, ddtw_distance
from gwo_de_dtw import controller
from gwo_de_dtw.problem import cargar_instancia

variants = ('binary_complex', 'counter_gain', 'diagonal',
            'vanilla_exploitation', 'vanilla_exploration')
# Costes relativos por familia según los tiempos de inst_00. Repartir primero
# las corridas largas evita esperar por una única instancia de 500 ítems.
weights = (0, 57, 144, 298, 61, 164, 302, 67, 152, 350)
plan = [[] for _ in range(80)]
loads = [0] * len(plan)
for family in sorted(range(1, 10), key=weights.__getitem__, reverse=True):
    for seed in range(1, 32):
        for variant in variants:
            rank = loads.index(min(loads))
            plan[rank].append((family, seed, variant))
            loads[rank] += weights[family]


@lru_cache(maxsize=9)
def instance(family):
    return cargar_instancia(f'instancias/mknapcb{family}.txt', 0)


def config(variant):
    cfg = StagnationConfig(window=40, band=4, min_slope=2., plateau_max=15,
                           patience=8, use_ddtw=True, adapt_thresholds=True,
                           p_low=40., p_high=60., improvement_tol=0.)
    if variant == 'diagonal':
        # El constructor interpreta 0 como banda automática. Fijarla después.
        cfg.band = 0
    return cfg


class CounterGain(StagnationMonitor):
    # Mantener los diagnósticos, pero excluir la rampa de la decisión y la racha.
    def update(self, value):
        previous = self.trigger_streak
        out = super().update(value)
        if out['ready']:
            eligible = (out['no_improve_len'] >= self.cfg.plateau_max and
                        out['D2_vs_const'] <= out['theta_c'])
            self.trigger_streak = previous + 1 if eligible else 0
            out.update(trigger_streak=self.trigger_streak,
                       fire=self.trigger_streak >= self.cfg.patience)
        return out


fields = ('file', 'index', 'policy', 'seed', 'best_fitness', 'known_optimum',
          'gap_pct', 'evaluations', 'generations', 'changes', 'elapsed_s', 'trace')


def run(root, task, generations):
    family, seed, variant = task
    start = monotonic()
    cfg = config(variant)
    policy = variant if variant.startswith('vanilla_') else 'binary_complex'
    # Sustitución local al proceso, incluso cuando el controlador se reinicia.
    original = controller.StagnationMonitor
    try:
        if variant == 'counter_gain':
            controller.StagnationMonitor = CounterGain
        r = controller.run_hybrid(instance(family), cfg, seed=seed, policy=policy,
            iterations=generations, pop_size=30, binarization='lb2',
            G1=.5, G2=.5, g3_exploit=.1, g3_explore=.1,
            dtw_kirito=False, hybrid_mode='competitive')
    finally:
        controller.StagnationMonitor = original
    if (r['evaluations'] != 30 + 120 * generations or len(r['monitor']) != generations
            or r['best_fitness'] != r['best_series'][-1] or not r['known_optimum']):
        raise ValueError(f'Invalid budget or result: {task}')
    name = f'mknapcb{family}_inst_00_{variant}_s{seed:02d}.npz'
    diagnostics = {k: np.array([m.get(k, np.nan) for m in r['monitor']])
                   for k in ('ready', 'fire', 'changed', 'no_improve_len', 'trigger_streak',
                             'D1_vs_ramp', 'D2_vs_const', 'delta', 'theta_c', 'theta_r', 'theta_delta')}
    tmp = root / (name + '.part')
    with tmp.open('xb') as stream:
        np.savez_compressed(stream, seed=seed, family=family, index=0, variant=variant,
            band=cfg.band, f_star=r['best_series'], mode_used=r['profile_series'],
            reference=r['known_optimum'], evaluations=30 + 120*np.arange(1, generations+1),
            **diagnostics)
    tmp.rename(root / name)
    return (f'mknapcb{family}.txt', 0, variant, seed, r['best_fitness'], r['known_optimum'],
            r['gap_pct'], r['evaluations'], generations, len(r['changes']), monotonic()-start, name)


def execute(root, rank, tasks, generations):
    with (root / f'rank_{rank}.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for task in tasks:
            writer.writerow(run(root, task, generations))
            stream.flush()


def merge(root, groups):
    tmp = root / 'runs.csv.part'
    with tmp.open('x', newline='') as output:
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        for rank, tasks in enumerate(groups):
            with (root / f'rank_{rank}.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            actual = [(row['file'], row['index'], int(row['seed']), row['policy']) for row in rows]
            if actual != [(f'mknapcb{f}.txt', '0', s, v) for f,s,v in tasks]:
                raise ValueError(f'Incomplete or unexpected results: rank {rank}')
            for row in rows:
                if not (root / row['trace']).stat().st_size:
                    raise ValueError(row['trace'])
                writer.writerow(row)
    tmp.rename(root / 'runs.csv')


mode = sys.argv[1]
if mode == '--dry-run':
    tasks = [t for group in plan for t in group]
    if len(tasks) != 1395 or len(set(tasks)) != 1395 or not all(plan):
        raise ValueError('Invalid plan')
    for f in range(1, 10):
        if instance(f)['optimo'] <= 0:
            raise ValueError(f'Missing reference: {f}')
    print('80 ranks | inst_00 | 9 families x 31 seeds x 5 variants = 1395 runs')
    print(*variants)
elif mode == '--smoke':
    tasks = [(1, 1, v) for v in variants]
    with TemporaryDirectory() as folder:
        root = Path(folder)
        execute(root, 0, tasks, 60)
        merge(root, [tasks])
        for v in variants:
            with np.load(root / f'mknapcb1_inst_00_{v}_s01.npz') as z:
                if len(z['f_star']) != 60 or z['band'] != (0 if v == 'diagonal' else 4):
                    raise ValueError(v)
                if v == 'diagonal':
                    expected = np.abs(np.diff(z['f_star'][:40])-2).sum()
                    if z['D1_vs_ramp'][39] != expected:
                        raise ValueError('Not diagonal')
                if v.startswith('vanilla_') and z['changed'].any():
                    raise ValueError(v)
    print('OK: 5 variants, 60 generations, NPZ and CSV')
elif mode == 'rank':
    rank = int(os.environ['SLURM_PROCID'])
    execute(Path(sys.argv[2]), rank, plan[rank], 1000)
elif mode == 'merge':
    merge(Path(sys.argv[2]), plan)
PY
)
if [[ $mode != --batch ]]; then
    exec python3 -B -c "$worker" "$mode"
fi
python3 -B -c "$worker" --dry-run
out="$PWD/resultados/ola_2027_${SLURM_JOB_ID}"
mkdir -p "$PWD/resultados"
mkdir "$out"
printf 'Resultados: %s\n' "$out"
srun --kill-on-bad-exit=1 --cpu-bind=cores python3 -B -c "$worker" rank "$out"
python3 -B -c "$worker" merge "$out"
printf 'Completadas 1395 corridas: %s/runs.csv\n' "$out"
