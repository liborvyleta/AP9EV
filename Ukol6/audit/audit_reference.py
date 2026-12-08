"""Audit 2: (a) uložená best_x všech 930 běhů přehodnocena REFERENČNÍ třídou GNBG; (b) algoritmy puštěné nad referenční třídou."""
import sys, dataclasses, math
from pathlib import Path
import numpy as np
from scipy.io import loadmat
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
REPO = Path(sys.argv[1])
from algorithms import ALGORITHMS, INIT_POP_SIZE
from run_experiment import result_path, FUNCTIONS, RUNS
import gnbg
from gnbg import Problem, Run

src = (REPO / "GNBG_instances.py").read_text(); ns = {"np": np}
exec(src[src.index("class GNBG"):src.index("# Get the current script's directory")], ns); GNBG = ns["GNBG"]
def reference(i, maxevals=10**9):
    g = loadmat(REPO / f"f{i}.mat")["GNBG"]; sc = lambda k: np.array([it[0] for it in g[k].flatten()])[0, 0]; a = lambda k: np.array(g[k][0, 0])
    return GNBG(maxevals, sc("AcceptanceThreshold"), sc("Dimension"), sc("o"), sc("MinCoordinate"), sc("MaxCoordinate"), a("Component_MinimumPosition"),
                np.array(g["ComponentSigma"][0, 0], dtype=np.float64), a("Component_H"), a("Mu"), a("Omega"), a("lambda"), a("RotationMatrix"), sc("OptimumValue"), a("OptimumPosition"))

# (a)
worst = 0.0
for f in FUNCTIONS:
    ref = reference(f); opt = ref.OptimumValue
    for a in ALGORITHMS:
        for i in range(RUNS):
            d = np.load(result_path(ROOT / "results", f, a, i))
            err_ref = max(ref.fitness(d["best_x"])[0] - opt, 0.0)
            diff = abs(err_ref - float(d["final_error"])); worst = max(worst, diff)
            assert diff < 1e-9 * max(1.0, err_ref), (f, a, i, err_ref, float(d["final_error"]))
            # úspěch podle zadání: |f - opt| < 1e-8 musí platit/neplatit shodně pro referenci
            assert (abs(ref.fitness(d["best_x"])[0] - opt) < 1e-8) == (float(d["final_error"]) < 1e-8), (f, a, i)
print(f"(a) 930 běhů: chyba z uloženého best_x přepočtená referenční třídou souhlasí; max absolutní odchylka {worst:.2e}")

# (b) algoritmy nad referencí, malý rozpočet; srovnání s rychlou verzí (FES, best_f, počty volání)
orig_values = Problem.values; BUDGET = 4000
for f in (11, 13, 16):
    prob = dataclasses.replace(Problem.load(f), max_evals=BUDGET)
    for idx, (name, alg) in enumerate(ALGORITHMS.items()):
        rng_a = np.random.default_rng([5, f, idx]); init = np.random.default_rng([6, f, idx]).uniform(prob.low, prob.high, (INIT_POP_SIZE, prob.dim))
        fast = Run(prob); alg(fast, init, rng_a); fast.finish()
        ref = reference(f, maxevals=BUDGET)                      # reference počítá FE sama a po MaxEvals už nepočítá
        Problem.values = lambda self, x, _r=ref: np.array([_r.fitness(row)[0] for row in np.atleast_2d(x)])
        try:
            rng_b = np.random.default_rng([5, f, idx]); slow = Run(prob); alg(slow, init, rng_b); slow.finish()
        finally:
            Problem.values = orig_values
        assert slow.fes == fast.fes == ref.FE == BUDGET, (name, slow.fes, fast.fes, ref.FE)
        assert math.isclose(slow.best_f, ref.BestFoundResult, rel_tol=1e-12), (name, slow.best_f, ref.BestFoundResult)
        rel = abs(slow.best_f - fast.best_f) / max(1.0, abs(fast.best_f))
        print(f"(b) f{f} {name:<20} FES {slow.fes}=ref.FE {ref.FE}; best_f ref-běh {slow.best_f:.6f} vs rychlý {fast.best_f:.6f} (rel. rozdíl {rel:.1e})")
