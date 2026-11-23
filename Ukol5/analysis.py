"""Doplňková analýza SOMA (importuje soma.py): diverzita roje v čase, citlivost na NP a na PRT.

Vytvoří diversity.png, np_sweep.csv / np_sweep.png, prt_sweep.csv / prt_sweep.png.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import soma
from soma import (COLORS, DIM, INK, INK_SECONDARY, MAXFES, PROBLEMS, RUNS, SEED, STRATEGIES, SURFACE,
                  initial_population, legend, make_run_seeds, run_soma, sparse_log_ticks, strategy_rng, style_axes)

NP_VALUES = [10, 25, 50, 100]
PRT_VALUES = [0.1, 0.3, 0.5, 0.7, 0.9]
SWEEP_FLOOR = 1e-12  # v grafech citlivosti se medián pod 1e-12 zobrazí na 1e-12


def sweep(param: str, values: list) -> list[dict]:
    """Medián finální fitness (30 běhů) pro každou funkci, strategii a hodnotu parametru `param` (np | prt)."""
    run_seeds = make_run_seeds(SEED)
    rows = []
    for problem, (func, low, high) in PROBLEMS.items():
        for strategy in STRATEGIES:
            for value in values:
                pop_size = value if param == "np" else STRATEGIES[strategy]
                prt = value if param == "prt" else soma.PRT
                finals, rounds = [], []
                for run_seed in run_seeds[problem]:
                    rng = strategy_rng(run_seed, list(STRATEGIES).index(strategy))
                    init_pos = initial_population(run_seed, low, high, pop_size)
                    res = run_soma(func, low, high, strategy, init_pos, rng, prt=prt)
                    assert res["fes"] == MAXFES
                    finals.append(res["best_f"])
                    rounds.append(res["rounds"])
                rows.append({"function": problem, "strategy": strategy, param: value,
                             "median": float(np.median(finals)), "mean": float(np.mean(finals)),
                             "reached_target": f"{int(np.sum(np.array(finals) <= soma.TARGET))}/{RUNS}",
                             "mean_rounds": float(np.mean(rounds))})
    soma._write_csv(f"{param}_sweep.csv", rows)
    return rows


def plot_sweep(rows: list[dict], param: str, xlabel: str, path: str, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor=SURFACE)
    for ax, problem in zip(axes.ravel(), PROBLEMS):
        for strategy in STRATEGIES:
            sub = [r for r in rows if r["function"] == problem and r["strategy"] == strategy]
            ax.plot([r[param] for r in sub], np.maximum([r["median"] for r in sub], SWEEP_FLOOR), color=COLORS[strategy],
                    linewidth=2, marker="o", markersize=6)
        ax.set_yscale("log")
        ax.set_xticks([r[param] for r in sub])
        sparse_log_ticks(ax)
        style_axes(ax, f"{problem} (D={DIM})", xlabel, f"Medián finální fitness po {MAXFES:,} FES".replace(",", " "))
    legend(fig, [plt.Line2D([], [], color=COLORS[s], linewidth=2, marker="o", label=s) for s in STRATEGIES])
    fig.suptitle(title, color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def diversity_over_time() -> list[dict]:
    """Medián diverzity roje po 20 000 a 100 000 FES (a graf přes celý běh)."""
    run_seeds = make_run_seeds(SEED)
    grid = np.linspace(100, MAXFES, 400)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor=SURFACE)
    rows = []
    for ax, (problem, (func, low, high)) in zip(axes.ravel(), PROBLEMS.items()):
        for k, (strategy, pop_size) in enumerate(STRATEGIES.items()):
            curves = []
            for run_seed in run_seeds[problem]:
                rng = strategy_rng(run_seed, k)
                res = run_soma(func, low, high, strategy, initial_population(run_seed, low, high, pop_size), rng)
                idx = np.searchsorted(res["diversity_fes"], grid, side="right") - 1
                curves.append(res["diversity_history"][np.maximum(idx, 0)])
            curves = np.maximum(np.array(curves), 1e-300)
            q1, med, q3 = np.percentile(curves, [25, 50, 75], axis=0)
            ax.fill_between(grid, q1, q3, color=COLORS[strategy], alpha=0.10, linewidth=0)
            ax.plot(grid, med, color=COLORS[strategy], linewidth=2)
            at = lambda f: float(med[np.searchsorted(grid, f)])  # noqa: E731
            rows.append({"function": problem, "strategy": strategy, "fes_20000": at(20_000), "fes_100000": med[-1]})
        ax.set_yscale("log")
        ax.set_xlim(0, MAXFES)
        sparse_log_ticks(ax)
        style_axes(ax, f"{problem} (D={DIM})", "Počet ohodnocení (FES)", "Diverzita roje")
    legend(fig, [plt.Line2D([], [], color=COLORS[s], linewidth=2, label=f"{s} (NP = {n})") for s, n in STRATEGIES.items()])
    fig.suptitle("Diverzita roje (vzdálenost od těžiště / úhlopříčka oblasti): medián a mezikvartilové pásmo", color=INK,
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig("diversity.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return rows


def main() -> None:
    soma.self_check()
    for row in diversity_over_time():
        print(f"diverzita  {row['function']:<11}{row['strategy']:<15}20k: {row['fes_20000']:.3g}  100k: {row['fes_100000']:.3g}")

    np_rows = sweep("np", NP_VALUES)
    plot_sweep(np_rows, "np", "Velikost populace NP", "np_sweep.png", "Citlivost SOMA na velikost populace (medián z 30 běhů)")
    prt_rows = sweep("prt", PRT_VALUES)
    plot_sweep(prt_rows, "prt", "PRT", "prt_sweep.png", "Citlivost SOMA na PRT (medián z 30 běhů)")

    for name, rows, key in (("NP", np_rows, "np"), ("PRT", prt_rows, "prt")):
        print(f"\nMedián finální fitness podle {name}:")
        for problem in PROBLEMS:
            for strategy in STRATEGIES:
                sub = [r for r in rows if r["function"] == problem and r["strategy"] == strategy]
                print(f"{problem:<11}{strategy:<15}" + "  ".join(f"{r[key]}: {r['median']:.2e} ({r['reached_target']})" for r in sub))


if __name__ == "__main__":
    main()
