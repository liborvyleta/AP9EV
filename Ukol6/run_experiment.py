"""Spustí experiment: každý z 10 algoritmů x každá funkce x 31 nezávislých běhů; výsledek každého běhu uloží zvlášť.

Je přerušitelný: hotové běhy (results/f<N>/<algoritmus>/run_XX.npz) se při dalším spuštění přeskočí,
takže stačí příkaz spustit znovu. Běhy se rozdělí mezi procesy (výchozí = počet jader).

    python run_experiment.py                      # celý experiment (funkce 11, 13, 16; 31 běhů)
    python run_experiment.py --runs 2 --max-evals 20000 --out smoke    # rychlý test do jiné složky
    python run_experiment.py --reference          # hodnoty počítá originální GNBG (reference_gnbg.py), výsledky do results_reference/

Každý soubor run_XX.npz obsahuje: grid_fes / grid_error (nejlepší chyba po k * max_evals / 1000 ohodnoceních),
final_error, fes (spotřebovaná ohodnocení), hit_fes (FES prvního bodu s chybou < 1e-8, jinak NaN),
seconds, best_x. S --reference navíc ref_fe, ref_best_f, ref_accept_fe (vlastní evidence originální třídy).
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")  # jedno vlákno na proces, jinak se procesy při násobení matic předbíhají

import argparse
import dataclasses
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

from algorithms import ALGORITHMS, INIT_POP_SIZE
from gnbg import Problem, Run
from reference_gnbg import ReferenceProblem
from self_check import self_check

FUNCTIONS = [11, 13, 16]  # individuálně přidělené funkce
RUNS = 31
SEED = 42
INIT_STREAM = 999  # index proudu náhodných čísel pro počáteční populaci (algoritmy mají 0..9)


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def result_path(out_dir: Path, func: int, algorithm: str, run_idx: int) -> Path:
    return out_dir / f"f{func}" / slug(algorithm) / f"run_{run_idx:02d}.npz"


@lru_cache(maxsize=None)
def load_problem(func: int, max_evals: int | None) -> Problem:
    problem = Problem.load(func)
    return dataclasses.replace(problem, max_evals=max_evals) if max_evals else problem


def is_valid(path: Path) -> bool:
    try:
        with np.load(path) as data:
            return "final_error" in data.files
    except Exception:  # noqa: BLE001 - nedokončený / poškozený soubor -> běh se zopakuje
        return False


def execute(job: tuple) -> tuple[int, str, int, float, float]:
    """Provede jeden běh a uloží ho (atomicky: nejdřív dočasný soubor, pak přejmenování)."""
    func, alg_idx, run_idx, out_dir, max_evals, reference = job
    algorithm = list(ALGORITHMS)[alg_idx]
    problem = load_problem(func, max_evals)
    if reference:  # hodnoty počítá originální GNBG.fitness (bod po bodu), vlastní instance na každý běh
        problem = ReferenceProblem.wrap(problem, func)
    init_pop = np.random.default_rng([SEED, func, run_idx, INIT_STREAM]).uniform(
        problem.low, problem.high, (INIT_POP_SIZE, problem.dim)
    )
    rng = np.random.default_rng([SEED, func, run_idx, alg_idx])
    run = Run(problem)
    start = time.perf_counter()
    ALGORITHMS[algorithm](run, init_pop, rng)
    run.finish()
    seconds = time.perf_counter() - start

    extra = {}
    if reference:
        ref = problem.ref
        accept = float(ref.AcceptanceReachPoint)  # inf = práh nedosažen
        if run.done and not np.isnan(run.hit_fes):  # zásah prahu: shoda s evidencí originální třídy
            assert accept == run.hit_fes, (accept, run.hit_fes)
        else:  # bez zásahu: shodná spotřeba FES i nejlepší hodnota
            assert np.isinf(accept) and ref.FE == run.fes and np.isclose(ref.BestFoundResult, run.best_f, rtol=1e-12, atol=0), (
                ref.FE, run.fes, ref.BestFoundResult, run.best_f)
        extra = dict(ref_fe=ref.FE, ref_best_f=ref.BestFoundResult, ref_accept_fe=accept)

    path = result_path(Path(out_dir), func, algorithm, run_idx)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        grid_fes=run.grid_fes,
        grid_error=run.grid_error,
        final_error=run.best_error,
        fes=run.fes,
        hit_fes=run.hit_fes,
        seconds=seconds,
        best_x=run.best_x,
        **extra,
    )
    os.replace(tmp, path)
    return func, algorithm, run_idx, run.best_error, seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--functions", type=int, nargs="+", default=FUNCTIONS)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=None, help="výchozí: results (results_reference s --reference)")
    parser.add_argument("--reference", action="store_true", help="hodnoty počítá originální třída GNBG (pomalé)")
    parser.add_argument("--max-evals", type=int, default=None, help="přepíše rozpočet FES (jen pro rychlý test)")
    args = parser.parse_args()
    if args.out is None:
        args.out = Path(__file__).parent / ("results_reference" if args.reference else "results")

    self_check()
    print("Kontrola funkčnosti: OK", flush=True)

    jobs = [
        (func, alg_idx, run_idx, str(args.out), args.max_evals, args.reference)
        for func in sorted(args.functions, reverse=True)  # nejdelší funkce (f16) první -> rovnoměrnější vytížení
        for run_idx in range(args.runs)
        for alg_idx in range(len(ALGORITHMS))
        if not (result_path(args.out, func, list(ALGORITHMS)[alg_idx], run_idx).exists()
                and is_valid(result_path(args.out, func, list(ALGORITHMS)[alg_idx], run_idx)))
    ]
    total = len(args.functions) * args.runs * len(ALGORITHMS)
    print(f"Hotovo {total - len(jobs)}/{total}; zbývá {len(jobs)} běhů, procesů: {args.workers}", flush=True)
    if not jobs:
        return

    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            func, algorithm, run_idx, error, seconds = future.result()
            elapsed = time.perf_counter() - started
            eta = elapsed / done * (len(jobs) - done)
            print(f"[{done}/{len(jobs)}] f{func} {algorithm:<20} běh {run_idx:2d}: chyba {error:.3e} ({seconds:.0f} s)"
                  f"  uplynulo {elapsed / 60:.1f} min, zbývá ~{eta / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
