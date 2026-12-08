"""Audit 3: stejná semantika jako v původních úkolech: PSO (Ukol4), DE (Ukol3), SOMA (Ukol5) musí dát na týchž datech a seedech IDENTICKOU
trajektorii; GA (Ukol2, jiné pořadí náhodných čísel) srovnáno statisticky."""
import sys, dataclasses, importlib.util
from pathlib import Path
import numpy as np
AP = Path(__file__).resolve().parent.parent.parent; sys.path.insert(0, str(AP / "Ukol6"))  # složky Ukol2-5 musí ležet vedle Ukol6
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    old = Path.cwd(); spec.loader.exec_module(m); return m
pso = load("pso4", AP / "Ukol4/pso.py"); de = load("de3", AP / "Ukol3/de.py"); soma5 = load("soma5", AP / "Ukol5/soma.py"); ga2 = load("ga2", AP / "Ukol2/ga_real.py")
import algorithms as A
from gnbg import Problem, Run
import functools

D, LOW, HIGH = 10, -5.12, 5.12
def make_problem(max_evals):  # jen nosič parametrů; hodnoty dodává podstrčená sféra
    return Problem("t", max_evals, 0.0, D, LOW, HIGH, 0.0, np.zeros(D), np.zeros((1, D)), np.zeros(1), np.ones((1, D)), np.zeros((1, 2)), np.zeros((1, 4)), np.ones(1), np.eye(D)[None])
orig = Problem.values
def with_func(func):
    Problem.values = lambda self, x: func(np.atleast_2d(x))

def compare(label, ours_best, theirs_best):
    ok = ours_best == theirs_best
    print(f"{'OK ' if ok else 'ROZDÍL'} {label:<34} naše {ours_best:.15e}  původní {theirs_best:.15e}")
    return ok

all_ok = True
# --- PSO (Ukol4): 3 varianty, tři funkce, 20 000 FES (hvězda i kruh, mimo oblast se neohodnocuje)
pso_map = {"PSO-1": pso.VARIANTS["PSO-1"], "PSO-2": pso.VARIANTS["PSO-2"], "PSO-3": pso.VARIANTS["PSO-3"]}
for fname in ("sphere", "rastrigin", "rosenbrock"):
    func = getattr(pso, fname)
    for name, variant in pso_map.items():
        init = np.random.default_rng(1).uniform(LOW, HIGH, (50, D))
        theirs = pso.run_pso(func, LOW, HIGH, variant, init, np.random.default_rng(2), maxfes=20000)
        with_func(func)
        try:
            run = Run(make_problem(20000)); A.ALGORITHMS[name](run, init, np.random.default_rng(2)); run.finish()
        finally: Problem.values = orig
        all_ok &= compare(f"{name} {fname}", run.best_f, theirs["best_f"]); assert run.fes == theirs["fes"] == 20000
# --- DE (Ukol3): 3 varianty, 200 generací
for fname in ("sphere", "rastrigin", "rosenbrock"):
    func = getattr(de, fname)
    for name, v in (("DE/rand/1/bin", "rand1"), ("DE/best/1/bin", "best1"), ("jDE", "jde")):
        init = np.random.default_rng(3).uniform(LOW, HIGH, (50, D))
        theirs = de.run_de(v, func, LOW, HIGH, init, np.random.default_rng(4), generations=200)
        with_func(func)
        try:
            run = Run(make_problem(50 + 50 * 200)); A.ALGORITHMS[name](run, init, np.random.default_rng(4)); run.finish()
        finally: Problem.values = orig
        all_ok &= compare(f"{name} {fname}", run.best_f, theirs["best_f"]); assert run.fes == 50 + 50 * 200
# --- SOMA (Ukol5): 3 strategie
for fname in ("sphere", "rastrigin", "rosenbrock"):
    func = getattr(soma5, fname)
    for name, strat in (("SOMA All-To-Best", "All-To-Best"), ("SOMA All-To-Random", "All-To-Random"), ("SOMA All-To-All", "All-To-All")):
        np_ = soma5.STRATEGIES[strat]; init = np.random.default_rng(5).uniform(LOW, HIGH, (50, D))
        theirs = soma5.run_soma(func, LOW, HIGH, strat, init[:np_], np.random.default_rng(6), maxfes=30000)
        with_func(func)
        try:
            run = Run(make_problem(30000)); A.ALGORITHMS[name](run, init, np.random.default_rng(6)); run.finish()
        finally: Problem.values = orig
        all_ok &= compare(f"{name} {fname}", run.best_f, theirs["best_f"]); assert run.fes == theirs["fes"] == 30000
print("PSO/DE/SOMA identické s původními úkoly:", all_ok)

# --- GA (Ukol2 Real-Gauss vs naše vektorizovaná): statisticky, Sphere a Rastrigin D=10, 10 000 FES, 30 běhů
ga2.DIM = D
for fname in ("sphere",):
    res_old, res_new = [], []
    for r in range(30):
        init_fn, mut, ev = ga2.make_real_variant("gauss", "Sphere") if "Sphere" in ga2.PROBLEMS else None
        ga2_hist = ga2.run_ga(init_fn, mut, ev, np.random.default_rng(100 + r))
        res_old.append(ga2_hist[-1])
        init = np.random.default_rng(200 + r).uniform(ga2.PROBLEMS["Sphere"][1], ga2.PROBLEMS["Sphere"][2], (50, D))
        lo, hi = ga2.PROBLEMS["Sphere"][1], ga2.PROBLEMS["Sphere"][2]
        prob = Problem("t", 10000, 0.0, D, lo, hi, 0.0, np.zeros(D), np.zeros((1, D)), np.zeros(1), np.ones((1, D)), np.zeros((1, 2)), np.zeros((1, 4)), np.ones(1), np.eye(D)[None])
        with_func(ga2.PROBLEMS["Sphere"][0])
        try:
            run = Run(prob); A.run_ga(run, init, np.random.default_rng(300 + r)); run.finish()
        finally: Problem.values = orig
        res_new.append(run.best_f)
    print(f"GA Sphere D=10, 10 000 FES: Ukol2 medián {np.median(res_old):.3e} (rozsah {min(res_old):.1e}–{max(res_old):.1e}); naše medián {np.median(res_new):.3e} (rozsah {min(res_new):.1e}–{max(res_new):.1e})")
