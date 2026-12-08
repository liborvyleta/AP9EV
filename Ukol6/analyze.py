"""Vyhodnocení: tabulka statistik (průměr, směrodatná odchylka, medián, minimum, maximum), surová data a grafy.

Čte results/f<N>/<algoritmus>/run_XX.npz (viz run_experiment.py) a vytvoří:
  statistics.csv / statistics.md   finální chyba (f - optimum) po skončení běhu, 31 běhů: 3 funkce x 10 algoritmů řádků
  statistics_extended.csv          navíc počet běhů s dosaženým prahem, průměrná spotřeba FES a čas
  raw_results.csv                  jeden řádek na běh (chyba, FES, FES do prahu, čas)
  convergence_f<N>.png             průměrný průběh nejlepší chyby podle počtu ohodnocení (10 algoritmů v každém grafu)

    python analyze.py [--results results]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from algorithms import ALGORITHMS
from run_experiment import FUNCTIONS, RUNS, result_path

THRESHOLD = 1e-8
LOG_FLOOR = 1e-12  # v grafech se průměrná chyba pod 1e-12 zobrazí na 1e-12 (logaritmická osa)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e6e5e1"
# rodiny algoritmů mají společný odstín, varianty se liší světlostí a stylem čáry
STYLE = {
    "GA (real, Gauss)": ("#52514e", "-"),
    "DE/rand/1/bin": ("#2a78d6", "-"),
    "DE/best/1/bin": ("#0b3d91", "--"),
    "jDE": ("#7fb2f0", "-"),
    "PSO-1": ("#eb6834", "-"),
    "PSO-2": ("#a8340f", "--"),
    "PSO-3": ("#f2a477", "-"),
    "SOMA All-To-Best": ("#1baf7a", "-"),
    "SOMA All-To-Random": ("#0d6b49", "--"),
    "SOMA All-To-All": ("#86d9b8", "-"),
}


def load(results_dir: Path, func: int, algorithm: str, runs: int) -> dict[str, np.ndarray]:
    """Načte všechny běhy jedné dvojice (funkce, algoritmus); chybějící běh = chyba (experiment nedoběhl)."""
    files = [result_path(results_dir, func, algorithm, i) for i in range(runs)]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"f{func} {algorithm}: chybí {len(missing)} běhů ({missing[:3]} ...); spusťte run_experiment.py")
    data = [np.load(f) for f in files]
    return {
        "final_error": np.array([float(d["final_error"]) for d in data]),
        "fes": np.array([int(d["fes"]) for d in data]),
        "hit_fes": np.array([float(d["hit_fes"]) for d in data]),
        "seconds": np.array([float(d["seconds"]) for d in data]),
        "grid_fes": data[0]["grid_fes"],
        "grid_error": np.vstack([d["grid_error"] for d in data]),
    }


def fmt(x: float) -> str:
    """Číslo pro tabulku: vědecký zápis (nuly zůstávají 0)."""
    return "0" if x == 0 else f"{x:.3e}"


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in row.items()})


def plot_convergence(func: int, curves: dict[str, tuple[np.ndarray, np.ndarray]], max_evals: int, runs: int) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.6), facecolor=SURFACE)
    for algorithm, (grid_fes, mean_error) in curves.items():
        color, linestyle = STYLE[algorithm]
        ax.plot(grid_fes, np.maximum(mean_error, LOG_FLOOR), color=color, linestyle=linestyle, linewidth=2, label=algorithm)
    ax.set_yscale("log")
    ax.set_xlim(0, max_evals)
    ax.set_facecolor(SURFACE)
    ax.set_title(f"GNBG f{func}: průměrná nejlepší chyba z {runs} běhů", color=INK, fontsize=12, loc="left")
    ax.set_xlabel("Počet ohodnocení účelové funkce (FES)", color=INK_SECONDARY)
    ax.set_ylabel("Průměrná chyba f − optimum (log)", color=INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY)
    ax.grid(True, which="major", color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    fig.savefig(Path(__file__).parent / f"convergence_f{func}.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--functions", type=int, nargs="+", default=FUNCTIONS)
    parser.add_argument("--runs", type=int, default=RUNS)
    args = parser.parse_args()
    out = Path(__file__).parent

    stats_rows, extended_rows, raw_rows = [], [], []
    for func in args.functions:
        curves = {}
        max_evals = None
        for algorithm in ALGORITHMS:
            r = load(args.results, func, algorithm, args.runs)
            e = r["final_error"]
            stats_rows.append(
                {
                    "function": f"f{func}",
                    "algorithm": algorithm,
                    "mean": float(e.mean()),
                    "std": float(e.std(ddof=1)),  # výběrová směrodatná odchylka (n - 1)
                    "median": float(np.median(e)),
                    "min": float(e.min()),
                    "max": float(e.max()),
                }
            )
            reached = int(np.sum(e < THRESHOLD))
            extended_rows.append(
                {
                    "function": f"f{func}",
                    "algorithm": algorithm,
                    "reached_threshold": f"{reached}/{args.runs}",
                    "mean_fes_used": float(r["fes"].mean()),
                    "mean_fes_to_threshold": float(np.nanmean(r["hit_fes"])) if reached else float("nan"),
                    "mean_seconds": float(r["seconds"].mean()),
                }
            )
            for i in range(args.runs):
                raw_rows.append(
                    {
                        "function": f"f{func}",
                        "algorithm": algorithm,
                        "run": i,
                        "final_error": float(e[i]),
                        "fes": int(r["fes"][i]),
                        "hit_fes": float(r["hit_fes"][i]),
                        "seconds": float(r["seconds"][i]),
                    }
                )
            curves[algorithm] = (r["grid_fes"], r["grid_error"].mean(axis=0))
            max_evals = int(r["grid_fes"][-1])
        plot_convergence(func, curves, max_evals, args.runs)

    write_csv(out / "statistics.csv", stats_rows)
    write_csv(out / "statistics_extended.csv", extended_rows)
    write_csv(out / "raw_results.csv", raw_rows)

    lines = ["| Funkce | Algoritmus | Průměr | Std.Dev. | Medián | Min. | Max. |", "|---|---|---|---|---|---|---|"]
    for row in stats_rows:
        lines.append(
            f"| {row['function']} | {row['algorithm']} | {fmt(row['mean'])} | {fmt(row['std'])} | "
            f"{fmt(row['median'])} | {fmt(row['min'])} | {fmt(row['max'])} |"
        )
    (out / "statistics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print()
    for row in extended_rows:
        print(f"{row['function']:<5}{row['algorithm']:<20} práh {row['reached_threshold']:>6}  "
              f"FES průměr {row['mean_fes_used']:>10.0f}  čas {row['mean_seconds']:>6.1f} s")


if __name__ == "__main__":
    main()
