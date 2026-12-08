"""Kontrola funkčnosti: pravidla zadání (rozpočet, zastavení, meze) pro všech 10 algoritmů a evidenci běhu.

Spouští se před experimentem (run_experiment.py), nebo samostatně:  python self_check.py
"""

from __future__ import annotations

import dataclasses

import numpy as np

import gnbg
from algorithms import ALGORITHMS, INIT_POP_SIZE
from gnbg import Problem, Run


def check_run_semantics(problem: Problem) -> None:
    """Run: počítání FES, oříznutí na rozpočet (neohodnocené body = +inf), zastavení při dosažení prahu."""
    rng = np.random.default_rng(0)
    x = rng.uniform(problem.low, problem.high, (100, problem.dim))

    # rozpočet: 30 ohodnocení, dávka 100 -> ohodnotí se jen prvních 30, ostatní +inf, done
    run = Run(dataclasses.replace(problem, max_evals=30))
    f = run.evaluate(x)
    assert run.fes == 30 and run.done and np.isfinite(f[:30]).all() and np.isinf(f[30:]).all()
    assert run.evaluate(x).shape == (100,) and run.fes == 30  # po konci další body nepřibývají
    run.finish()
    assert (np.diff(run.grid_error) <= 0).all() and run.grid_error[-1] == run.best_error

    # práh: nastaven tak, aby ho splnil až určitý bod; počítá se jen do prvního zásahu
    values = problem.values(x)
    running_error = np.maximum(np.minimum.accumulate(values) - problem.optimum_value, 0.0)
    drops = np.flatnonzero(np.diff(running_error) < 0) + 1  # indexy, kde průběžné minimum skutečně klesne
    i = int(drops[drops >= 5][0])
    threshold = (running_error[i] + running_error[i - 1]) / 2  # práh se poprvé splní přesně na indexu i
    first_hit = int(np.flatnonzero(running_error < threshold)[0])
    assert first_hit == i
    run = Run(dataclasses.replace(problem, threshold=threshold))
    run.evaluate(x)
    assert run.done and run.fes == first_hit + 1 and run.hit_fes == run.fes, (run.fes, first_hit)
    assert run.best_error < threshold and np.isclose(run.best_error, running_error[first_hit])

    # historie po dávkách == historie po jednom bodu
    one_by_one = Run(dataclasses.replace(problem, max_evals=100))
    for row in x:
        one_by_one.evaluate(row[None, :])
    batched = Run(dataclasses.replace(problem, max_evals=100))
    batched.evaluate(x)
    # (shoda s tolerancí: maticové násobení pro 1 a pro 100 řádků se liší v posledních bitech)
    assert np.allclose(one_by_one.grid_error, batched.grid_error, rtol=1e-12, atol=1e-9)
    assert one_by_one.fes == batched.fes == 100


def check_algorithms(problem: Problem, budget: int = 3000) -> None:
    """Každý algoritmus: přesně `budget` ohodnocení (není násobkem dávky), jen body uvnitř oblasti, monotónní historie."""
    original = Problem.values
    for i, (name, algorithm) in enumerate(ALGORITHMS.items()):
        evaluated: list[np.ndarray] = []

        def spy(self, x, _log=evaluated):
            _log.append(np.atleast_2d(x).copy())
            return original(self, x)

        Problem.values = spy
        try:
            rng = np.random.default_rng(100 + i)
            init = rng.uniform(problem.low, problem.high, (INIT_POP_SIZE, problem.dim))
            run = Run(dataclasses.replace(problem, max_evals=budget))
            algorithm(run, init, rng)
            run.finish()
        finally:
            Problem.values = original
        points = np.vstack(evaluated)
        assert run.fes == budget == len(points), f"{name}: {run.fes} FES, {len(points)} volání"
        assert points.min() >= problem.low and points.max() <= problem.high, f"{name}: ohodnocení mimo oblast"
        assert (np.diff(run.grid_error) <= 0).all(), f"{name}: historie není monotónní"
        assert np.isclose(run.best_error, max(original(problem, run.best_x[None, :])[0] - problem.optimum_value, 0.0))
        assert np.isclose(run.best_error, max(original(problem, points).min() - problem.optimum_value, 0.0))
        assert (run.best_x >= problem.low).all() and (run.best_x <= problem.high).all()


def check_algorithms_stop_at_target(problem: Problem) -> None:
    """S velmi volným prahem se každý algoritmus zastaví hned při prvním zásahu (a spotřebuje méně než rozpočet)."""
    for i, (name, algorithm) in enumerate(ALGORITHMS.items()):
        rng = np.random.default_rng(500 + i)
        init = rng.uniform(problem.low, problem.high, (INIT_POP_SIZE, problem.dim))
        base_error = max(problem.values(init).min() - problem.optimum_value, 0.0)
        loose = dataclasses.replace(problem, max_evals=20000, threshold=base_error / 2)
        run = Run(loose)
        algorithm(run, init, rng)
        run.finish()
        assert run.done and run.hit_fes == run.fes and run.fes < loose.max_evals, f"{name}: nezastavil se na prahu"
        assert run.best_error < loose.threshold


def self_check(functions: tuple[int, ...] = (11, 16)) -> None:
    for index in functions:  # jednokomponentová (f11) i vícekomponentová (f16) funkce
        problem = Problem.load(index)
        assert problem.low < problem.high and (problem.optimum_position >= problem.low).all()
        assert abs(problem.values(problem.optimum_position[None, :])[0] - problem.optimum_value) < 1e-8
        check_run_semantics(problem)
        check_algorithms(problem)
        check_algorithms_stop_at_target(problem)
    assert len(ALGORITHMS) == 10 and gnbg.GRID_POINTS == 1000


if __name__ == "__main__":
    self_check()
    print("Kontrola funkčnosti: OK")
