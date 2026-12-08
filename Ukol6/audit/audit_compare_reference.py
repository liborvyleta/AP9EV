"""Audit 5: výsledky experimentu s ORIGINÁLNÍ třídou GNBG (results_reference/) vs. vektorizovaná verze (results/).

Stejná semínka, stejné algoritmy; liší se jen výpočet hodnoty funkce (bod po bodu originálem vs. po dávkách).
Porovná všech 930 běhů (chyba, FES, FES do prahu, průběh), statistiky a pořadí algoritmů; zapíše
statistics_reference.csv a comparison_reference_vs_vectorized.csv do složky Ukol6.
"""
import csv, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from algorithms import ALGORITHMS
from run_experiment import FUNCTIONS, RUNS, result_path

def load(d, f, a):
    r = [np.load(result_path(ROOT / d, f, a, i)) for i in range(RUNS)]
    return {k: np.array([x[k] for x in r]) for k in ("final_error", "fes", "hit_fes", "grid_error")}

total = identical = 0; onsets = []; rows = []; ranks = {}
for f in FUNCTIONS:
    means = {}
    for a in ALGORITHMS:
        R, V = load("results_reference", f, a), load("results", f, a)
        for i in range(RUNS):
            total += 1
            same_hit = (np.isnan(R["hit_fes"][i]) and np.isnan(V["hit_fes"][i])) or R["hit_fes"][i] == V["hit_fes"][i]
            ok = np.isclose(R["final_error"][i], V["final_error"][i], rtol=1e-6, atol=0) and R["fes"][i] == V["fes"][i] and same_hit
            identical += ok
            if not ok:
                neq = np.flatnonzero(~np.isclose(R["grid_error"][i], V["grid_error"][i], rtol=1e-9, atol=1e-12))
                onsets.append(neq[0] if neq.size else -1)
        n_diff = int(sum(not (np.isclose(R["final_error"][i], V["final_error"][i], rtol=1e-6, atol=0) and R["fes"][i] == V["fes"][i]) for i in range(RUNS)))
        stat = lambda e: (e.mean(), e.std(ddof=1), np.median(e), e.min(), e.max())
        sr, sv = stat(R["final_error"]), stat(V["final_error"])
        means[a] = sr[0]
        rows.append({"function": f"f{f}", "algorithm": a, "runs_different": n_diff,
                     "reached_ref": int((R["final_error"] < 1e-8).sum()), "reached_vec": int((V["final_error"] < 1e-8).sum()),
                     **{f"{n}_ref": float(x) for n, x in zip(("mean", "std", "median", "min", "max"), sr)},
                     **{f"{n}_vec": float(x) for n, x in zip(("mean", "std", "median", "min", "max"), sv)}})
    order = sorted(means, key=means.get)
    ranks[f] = {a: order.index(a) + 1 for a in ALGORITHMS}
vec_means = {}
for f in FUNCTIONS:
    vm = {r["algorithm"]: r["mean_vec"] for r in rows if r["function"] == f"f{f}"}
    o = sorted(vm, key=vm.get); vec_means[f] = {a: o.index(a) + 1 for a in ALGORITHMS}
print(f"Běhy: {total}; shodné (chyba rel. 1e-6, FES, FES do prahu): {identical}; odlišné: {total - identical}")
print("Odlišné běhy podle algoritmu:")
for r in rows:
    if r["runs_different"]: print(f"  {r['function']} {r['algorithm']:<18} {r['runs_different']:>2}/31")
print("Nejdřívější rozdíl v průběhu (1000 kontrolních bodů, index): min", min(onsets), "medián", int(np.median(onsets)), "(-1 = v průběhu bez rozdílu)")
print("Prahy dosažené: shodně u všech dvojic:", all(r["reached_ref"] == r["reached_vec"] for r in rows))
ident = [r for r in rows if r["runs_different"] == 0]
print("Dvojic (funkce, algoritmus) bez jediného odlišného běhu:", len(ident), "z", len(rows))
chg = [(f, a, vec_means[f][a], ranks[f][a]) for f in FUNCTIONS for a in ALGORITHMS if vec_means[f][a] != ranks[f][a]]
print("Změna pořadí podle průměru (funkce, algoritmus, vektorizovaná, originál):", chg)
for r in rows:
    if r["runs_different"]:
        d = lambda k: abs(r[k + "_ref"] - r[k + "_vec"]) / max(abs(r[k + "_vec"]), 1e-12)
        print(f"  {r['function']} {r['algorithm']:<18} rel. rozdíl: průměr {d('mean'):.1%}, medián {d('median'):.1%}, std {d('std'):.1%}")
with open(ROOT / "comparison_reference_vs_vectorized.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
    for r in rows: w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
with open(ROOT / "statistics_reference.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["function", "algorithm", "mean", "std", "median", "min", "max"])
    for r in rows: w.writerow([r["function"], r["algorithm"], *[f"{r[k + '_ref']:.10g}" for k in ("mean", "std", "median", "min", "max")]])
