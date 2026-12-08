"""Audit 1: uložená data vs. zadání + přepočet statistik nezávisle na analyze.py + kontrola tvrzení v README."""
import sys, csv, math, collections, re
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from algorithms import ALGORITHMS
from run_experiment import result_path, FUNCTIONS, RUNS
from gnbg import Problem

problems = {f: Problem.load(f) for f in FUNCTIONS}
assert FUNCTIONS == [11, 13, 16] and RUNS == 31 and len(ALGORITHMS) == 10
data, issues = {}, []
for f in FUNCTIONS:
    p = problems[f]
    for a in ALGORITHMS:
        runs = []
        for i in range(RUNS):
            path = result_path(ROOT / "results", f, a, i)
            if not path.exists(): issues.append(f"chybí {path}"); continue
            d = np.load(path); runs.append({k: d[k] for k in d.files})
        data[f, a] = runs
        for i, r in enumerate(runs):
            tag = f"f{f} {a} run{i}"
            err, fes, hit = float(r["final_error"]), int(r["fes"]), float(r["hit_fes"])
            if not np.isfinite(err) or err < 0: issues.append(f"{tag}: chyba {err}")
            if err < 1e-8:
                if not (hit == fes and fes <= p.max_evals): issues.append(f"{tag}: úspěch, ale hit_fes {hit} != fes {fes}")
            else:
                if not (fes == p.max_evals and math.isnan(hit)): issues.append(f"{tag}: neúspěch, ale fes {fes}/{p.max_evals}, hit {hit}")
            ge = r["grid_error"]
            if not (np.all(np.diff(ge) <= 0) and ge[-1] == err and np.isfinite(ge).all()): issues.append(f"{tag}: historie")
            if len(ge) != 1000 or int(r["grid_fes"][-1]) != p.max_evals: issues.append(f"{tag}: mřížka")
            bx = r["best_x"]
            if not ((bx >= p.low).all() and (bx <= p.high).all()): issues.append(f"{tag}: best_x mimo meze")
            # historie nesmí obsahovat chybu nižší než práh dřív, než běh skončil (hit)
            if err < 1e-8 and hit < p.max_evals:
                k = np.searchsorted(r["grid_fes"], hit, side="left")
                if k > 0 and ge[k - 1] < 1e-8: issues.append(f"{tag}: práh v historii dřív než hit_fes")
print("počet souborů:", sum(len(v) for v in data.values()), "(má být 930); problémů:", len(issues)); [print("  ", x) for x in issues[:20]]

# přepočet statistik nezávisle
stat = {(r["function"], r["algorithm"]): r for r in csv.DictReader(open(ROOT / "statistics.csv"))}
bad = 0
for (f, a), runs in data.items():
    e = np.array([float(r["final_error"]) for r in runs]); row = stat[f"f{f}", a]
    for key, val in (("mean", e.mean()), ("std", e.std(ddof=1)), ("median", np.median(e)), ("min", e.min()), ("max", e.max())):
        if not math.isclose(float(row[key]), val, rel_tol=1e-8, abs_tol=1e-300): bad += 1; print("nesedí", f, a, key, row[key], val)
print("statistics.csv vs přepočet: nesrovnalostí", bad, "z", 5 * len(data))

# README: každé číslo v tabulce 5.1 musí odpovídat statistics.csv (formát %.3e)
readme = (ROOT / "README.md").read_text()
rows = re.findall(r"^\| (f\d+) \| ([^|]+?) \| ([0-9.e+\-]+) \| ([0-9.e+\-]+) \| ([0-9.e+\-]+) \| ([0-9.e+\-]+) \| ([0-9.e+\-]+) \|$", readme, re.M)
assert len(rows) == 30, len(rows)
for f, a, *vals in rows:
    ref = stat[f, a]
    for key, v in zip(("mean", "std", "median", "min", "max"), vals):
        assert v == (f"{float(ref[key]):.3e}" if float(ref[key]) != 0 else "0"), (f, a, key, v, ref[key])
print("tabulka v README = statistics.csv: OK (30 řádků)")

# tvrzení z vyhodnocení
def errs(f, a): return np.array([float(r["final_error"]) for r in data[f, a]])
def hits(f, a): return int((errs(f, a) < 1e-8).sum())
def mfes(f, a):
    h = [float(r["hit_fes"]) for r in data[f, a] if not math.isnan(float(r["hit_fes"]))]
    return np.mean(h) if h else float("nan")
print("f11 úspěchy:", {a: hits(11, a) for a in ALGORITHMS})
print("f11 průměrné FES do prahu: DE/rand", round(mfes(11, "DE/rand/1/bin")), " jDE", round(mfes(11, "jDE")), " poměr", round(1 - mfes(11, "jDE") / mfes(11, "DE/rand/1/bin"), 3))
print("f13 úspěchy:", {a: hits(13, a) for a in ALGORITHMS})
print("f16 úspěchy:", {a: hits(16, a) for a in ALGORITHMS}, "celkem", sum(hits(16, a) for a in ALGORITHMS), "z", 10 * RUNS)
levels = np.array([0.0] + list(problems[16].comp_sigma - problems[16].optimum_value)); print("f16 hladiny (sigma_k - opt):", np.round(levels, 3))
allerr = np.concatenate([errs(16, a) for a in ALGORITHMS]); onlevel = np.array([np.min(np.abs(allerr - l[None]) if False else np.abs(e - levels)) < 0.5 for e in allerr])
print(f"f16: {onlevel.sum()} z {len(allerr)} běhů končí do 0,5 od některé hladiny; mimo hladiny: {(~onlevel).sum()}")
for a in ALGORITHMS:
    e = errs(16, a); on = np.array([np.min(np.abs(x - levels)) < 0.5 for x in e]); print(f"   {a:<20} na hladině {on.sum():>2}/31, mimo {np.sort(e[~on]).round(1)[:6]}")
