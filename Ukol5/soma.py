"""SOMA (Self-Organizing Migrating Algorithm): strategie All-To-Best, All-To-Random, All-To-All.

Migrace jedince i k leaderovi L (po jednotlivých složkách j):

    x_ij(t) = x_ij,start + (x_Lj - x_ij,start) * t * PRTVector_j,   t = Step, 2 Step, ..., PathLength
    PRTVector_j = 1, pokud rand_j < PRT, jinak 0

Jedinec se po migraci přesune na nejlepší bod své cesty (včetně startu, tj. nikdy se nezhorší).

  All-To-Best   (All-To-One): leaderem je nejlepší jedinec na začátku migračního kola;
                              všichni ostatní k němu migrují.
  All-To-Random:              leader se na začátku kola vybere náhodně; všichni ostatní k němu migrují.
  All-To-All:                 každý jedinec migruje ke všem ostatním (vždy z původní startovní pozice);
                              nové pozice se uplatní až po dokončení migrací všech jedinců.

Ukončení: MAXFES ohodnocení (MinDiv ze schématu se nepoužívá, aby se vždy vyčerpal celý rozpočet).
Body cesty, které by vyšly mimo prohledávanou oblast, mají příslušnou složku náhodně
přegenerovanou uvnitř oblasti, takže se vždy ohodnocují jen přípustné body.

Experiment: Sphere, Rosenbrock, Rastrigin, Schwefel; D = 10; MAXFES = 100 000; 30 nezávislých běhů.
"""

from __future__ import annotations

import csv
import math
from itertools import combinations
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullLocator

# Společné parametry experimentu
DIM = 10
MAXFES = 10_000 * DIM
RUNS = 30
SEED = 42

# Řídicí parametry SOMA (doporučení ze slidů: PathLength 2-3, Step 0,11, PRT 0,3)
PATH_LENGTH = 3.0
STEP = 0.11
PRT = 0.3

# Velikost populace podle strategie (slidy: min. 25 pro ATO/ATR, nižší hodnoty pro ATA kvůli rozpočtu)
STRATEGIES: dict[str, int] = {
    "All-To-Best": 25,
    "All-To-Random": 25,
    "All-To-All": 10,
}

# Práh pro "počet ohodnocení do dosažení cíle"
TARGET = 1e-8

STATISTICS_CSV_PATH = "statistics.csv"
SIGNIFICANCE_CSV_PATH = "significance.csv"
CONVERGENCE_PLOT_PATH = "convergence.png"
BOXPLOT_PATH = "final_boxplot.png"

# ---------------------------------------------------------------------------
# Účelové funkce (vstup: pole (n, D), výstup: pole (n,))
# ---------------------------------------------------------------------------


def sphere(x: np.ndarray) -> np.ndarray:
    """Sphere: sum(x_i^2); minimum 0 v bodě 0."""
    return np.sum(x**2, axis=1)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    """Rosenbrock: sum(100 (x_{i+1}-x_i^2)^2 + (1-x_i)^2); minimum 0 v bodě 1."""
    return np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2, axis=1)


def rastrigin(x: np.ndarray) -> np.ndarray:
    """Rastrigin: 10 D + sum(x_i^2 - 10 cos(2 pi x_i)); minimum 0 v bodě 0."""
    return 10.0 * x.shape[1] + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1)


SCHWEFEL_OFFSET = 418.9828872724337  # přesná konstanta -> minimum je 0


def schwefel(x: np.ndarray) -> np.ndarray:
    """Schwefel: 418,98... D - sum(x_i sin(sqrt|x_i|)); minimum 0 v bodě 420,9687."""
    return SCHWEFEL_OFFSET * x.shape[1] - np.sum(x * np.sin(np.sqrt(np.abs(x))), axis=1)


def abs_sum(x: np.ndarray) -> np.ndarray:
    """f(x) = |x_1| + ... + |x_D|; účelová funkce z ručního příkladu ve schématu SOMA."""
    return np.sum(np.abs(x), axis=1)


# název -> (funkce, dolní mez, horní mez)
PROBLEMS: dict[str, tuple[Callable[[np.ndarray], np.ndarray], float, float]] = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5.0, 10.0),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Schwefel": (schwefel, -500.0, 500.0),
}

# ---------------------------------------------------------------------------
# Jádro SOMA
# ---------------------------------------------------------------------------


def path_steps(path_length: float = PATH_LENGTH, step: float = STEP) -> np.ndarray:
    """t = Step, 2 Step, ..., nejvýše PathLength (start t = 0 je už ohodnocen, nepočítá se znovu)."""
    n = int(math.floor(path_length / step + 1e-9))
    return step * np.arange(1, n + 1)


def make_prt_vector(rng: np.random.Generator, shape: tuple[int, ...], prt: float = PRT) -> np.ndarray:
    """PRTVector: 1, pokud rand < PRT. Aspoň jedna složka na cestu je vždy 1 (jinak by se jedinec nehýbal)."""
    vec = np.atleast_2d(rng.random(shape) < prt)
    empty = np.flatnonzero(~vec.any(axis=-1))
    if empty.size:
        vec[empty, rng.integers(0, vec.shape[-1], size=empty.size)] = True
    return vec.reshape(shape).astype(float)


def migration_path(start: np.ndarray, leader: np.ndarray, t: np.ndarray, prt_vec: np.ndarray) -> np.ndarray:
    """Body cesty ze startu k leaderovi, tvar (..., len(t), D); start, leader a prt_vec mají tvar (..., D)."""
    return start[..., None, :] + (leader - start)[..., None, :] * t[:, None] * prt_vec[..., None, :]


def swarm_diversity(pos: np.ndarray, low: float, high: float) -> float:
    """Diverzita roje: průměrná vzdálenost jedinců od těžiště, normovaná úhlopříčkou oblasti."""
    return float(np.mean(np.linalg.norm(pos - pos.mean(axis=0), axis=1)) / ((high - low) * math.sqrt(pos.shape[1])))


class _Tracker:
    """Počítá ohodnocení (přesně do MAXFES) a eviduje nejlepší dosud nalezený bod a jeho historii."""

    def __init__(self, func: Callable[[np.ndarray], np.ndarray], maxfes: int, dim: int) -> None:
        self.func, self.maxfes = func, maxfes
        self.fes = 0
        self.best_f = math.inf
        self.best_x = np.zeros(dim)
        self.fes_history: list[int] = []
        self.best_history: list[float] = []

    @property
    def exhausted(self) -> bool:
        return self.fes >= self.maxfes

    def evaluate(self, points: np.ndarray) -> np.ndarray:
        """Ohodnotí body (max. do zbytku rozpočtu); vrací náklady jen ohodnocené počáteční části."""
        points = points[: self.maxfes - self.fes]
        if len(points) == 0:
            return np.empty(0)
        costs = self.func(points)
        self.fes += len(points)
        k = int(np.argmin(costs))
        if costs[k] < self.best_f:
            self.best_f, self.best_x = float(costs[k]), points[k].copy()
        self.fes_history.append(self.fes)
        self.best_history.append(self.best_f)
        return costs


def run_soma(
    func: Callable[[np.ndarray], np.ndarray],
    low: float,
    high: float,
    strategy: str,
    init_pos: np.ndarray,
    rng: np.random.Generator,
    maxfes: int = MAXFES,
    path_length: float = PATH_LENGTH,
    step: float = STEP,
    prt: float = PRT,
) -> dict:
    """Spustí SOMA se zadanou strategií z dané počáteční populace; končí po `maxfes` ohodnoceních.

    Vrací: fes_history a best_history (nejlepší nalezená fitness po každém volání účelové funkce),
    best_x, best_f, fes, rounds (dokončená migrační kola), diversity_fes / diversity_history
    (diverzita roje po každém kole), resampled_ratio (podíl složek cesty přegenerovaných kvůli
    mezím oblasti).
    """
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    pop_size, dim = init_pos.shape
    t = path_steps(path_length, step)

    pos = init_pos.copy()
    tracker = _Tracker(func, maxfes, dim)
    cost = tracker.evaluate(pos)
    if len(cost) < pop_size:  # rozpočet nestačí ani na počáteční populaci
        return _result(tracker, 0, [], [], 0, 0)

    rounds = 0
    div_fes: list[int] = [tracker.fes]
    div_hist: list[float] = [swarm_diversity(pos, low, high)]
    resampled = 0
    components = 0

    def fit_to_bounds(points: np.ndarray) -> np.ndarray:
        """Složky mimo oblast se přegenerují rovnoměrně v oblasti."""
        nonlocal resampled, components
        outside = (points < low) | (points > high)
        resampled += int(outside.sum())
        components += outside.size
        if outside.any():
            points = points.copy()
            points[outside] = rng.uniform(low, high, int(outside.sum()))
        return points

    full_round = round_cost(strategy, pop_size, path_length, step)
    while not tracker.exhausted:
        fes_at_round_start = tracker.fes
        if strategy == "All-To-All":
            new_pos, new_cost = pos.copy(), cost.copy()
            for i in range(pop_size):
                leaders = np.delete(pos, i, axis=0)  # všichni ostatní v původní (startovní) poloze
                prt_vec = make_prt_vector(rng, leaders.shape, prt)
                path = fit_to_bounds(migration_path(np.broadcast_to(pos[i], leaders.shape), leaders, t, prt_vec))
                path = path.reshape(-1, dim)
                c = tracker.evaluate(path)
                if len(c):
                    k = int(np.argmin(c))
                    if c[k] < new_cost[i]:
                        new_pos[i], new_cost[i] = path[k], c[k]
                if tracker.exhausted:
                    break
            pos, cost = new_pos, new_cost  # pozice se uplatní až po migraci všech jedinců
        else:
            leader = int(np.argmin(cost)) if strategy == "All-To-Best" else int(rng.integers(pop_size))
            for i in range(pop_size):
                if i == leader:
                    continue
                prt_vec = make_prt_vector(rng, (dim,), prt)
                path = fit_to_bounds(migration_path(pos[i], pos[leader], t, prt_vec))
                c = tracker.evaluate(path)
                if len(c):
                    k = int(np.argmin(c))
                    if c[k] < cost[i]:
                        pos[i], cost[i] = path[k], c[k]
                if tracker.exhausted:
                    break
        if tracker.fes - fes_at_round_start < full_round:  # kolo přerušené koncem rozpočtu se nepočítá
            break
        rounds += 1
        div_fes.append(tracker.fes)
        div_hist.append(swarm_diversity(pos, low, high))

    return _result(tracker, rounds, div_fes, div_hist, resampled, components)


def _result(tracker: _Tracker, rounds: int, div_fes: list, div_hist: list, resampled: int, components: int) -> dict:
    return {
        "fes_history": np.array(tracker.fes_history),
        "best_history": np.array(tracker.best_history),
        "best_x": tracker.best_x,
        "best_f": tracker.best_f,
        "fes": tracker.fes,
        "rounds": rounds,
        "diversity_fes": np.array(div_fes),
        "diversity_history": np.array(div_hist),
        "resampled_ratio": resampled / components if components else 0.0,
    }


def best_at(result: dict, fes_grid: np.ndarray) -> np.ndarray:
    """Nejlepší fitness po `fes_grid` ohodnoceních (poslední záznam s fes <= zadanému bodu)."""
    idx = np.searchsorted(result["fes_history"], fes_grid, side="right") - 1
    return result["best_history"][np.maximum(idx, 0)]


def fes_to_target(result: dict, target: float = TARGET) -> float:
    """Počet ohodnocení prvního záznamu s nejlepší fitness <= target; NaN, pokud cíl nebyl dosažen."""
    hit = np.nonzero(result["best_history"] <= target)[0]
    return float(result["fes_history"][hit[0]]) if hit.size else float("nan")


def round_cost(strategy: str, pop_size: int, path_length: float = PATH_LENGTH, step: float = STEP) -> int:
    """Počet ohodnocení jednoho migračního kola (CFE na jednu migraci ze slidů)."""
    n_steps = len(path_steps(path_length, step))
    pairs = pop_size * (pop_size - 1) if strategy == "All-To-All" else pop_size - 1
    return pairs * n_steps


# ---------------------------------------------------------------------------
# Kontrola funkčnosti
# ---------------------------------------------------------------------------


def self_check() -> None:
    """Ověří SOMA proti ručnímu příkladu ze schématu a pravidla ze zadání (rozpočet, meze, CFE)."""
    # 1) Příklad ze schématu: účelová funkce sum|x|, D = 6, Step = 0,3, PathLength = 3,
    #    aktuální jedinec = Individual 2, Leader = Individual 5, PRTVector = (1, 0, 0, 1, 0, 1).
    start = np.array([-46.635691, 54.036685, 51.282894, 15.080129, 57.155744, -37.172056])
    leader = np.array([35.822343, 24.111443, 24.657689, 5.8142407, 12.43856, 4.6835676])
    prt_vec = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    t = np.concatenate([[0.0], path_steps(3.0, 0.3)])  # schéma uvádí i t = 0
    assert len(t) == 11 and math.isclose(t[-1], 3.0)
    path = migration_path(start, leader, t, prt_vec)
    assert np.allclose(path[1], [-21.898281, 54.036685, 51.282894, 12.300362, 57.155744, -24.615369], atol=1e-5)
    assert np.allclose(path[2], [2.8391294, 54.036685, 51.282894, 9.5205959, 57.155744, -12.058682], atol=1e-5)
    assert np.allclose(path[10], [200.73841, 54.036685, 51.282894, -12.71754, 57.155744, 88.394815], atol=1e-4)
    costs = abs_sum(path)
    assert np.allclose(costs[[0, 1, 2, 10]], [261.3632, 221.28934, 186.89373, 464.32608], atol=1e-4)
    assert math.isclose(costs.min(), 186.89373, abs_tol=1e-4) and int(np.argmin(costs)) == 2  # nová pozice jedince

    # 2) PRTVector: vždy aspoň jedna jednička; průměrný podíl jedniček ~ PRT
    vec = make_prt_vector(np.random.default_rng(0), (20000, DIM), 0.3)
    assert (vec.sum(axis=1) >= 1).all() and abs(vec.mean() - 0.3) < 0.02
    assert make_prt_vector(np.random.default_rng(0), (DIM,), 0.0).sum() == 1.0
    assert len(path_steps(3.0, 0.11)) == 27

    low, high = -5.12, 5.12
    for i, (strategy, pop_size) in enumerate(STRATEGIES.items()):
        # 3) rozpočet a meze: přesně `budget` ohodnocení, všechna uvnitř oblasti, best nikdy nezhorší
        evaluated: list[np.ndarray] = []

        def spy(x: np.ndarray) -> np.ndarray:
            evaluated.append(x.copy())
            return sphere(x)

        rng = np.random.default_rng(1000 + i)
        budget = 5003  # záměrně není násobkem velikosti kola -> poslední kolo se přeruší
        res = run_soma(spy, low, high, strategy, rng.uniform(low, high, (pop_size, DIM)), rng, maxfes=budget)
        points = np.vstack(evaluated)
        assert len(points) == res["fes"] == budget, f"{strategy}: špatný počet ohodnocení"
        assert points.min() >= low and points.max() <= high, f"{strategy}: ohodnocení mimo oblast"
        assert np.all(np.diff(res["best_history"]) <= 0), f"{strategy}: nejlepší fitness se zhoršila"
        assert math.isclose(res["best_f"], float(sphere(points).min()))

        # 4) CFE: jedno kolo stojí (NP-1)*PathLength/Step (ATB, ATR), resp. NP*(NP-1)*PathLength/Step (ATA)
        cost_round = round_cost(strategy, pop_size)
        expected = (pop_size - 1) * 27 if strategy != "All-To-All" else pop_size * (pop_size - 1) * 27
        assert cost_round == expected
        rng = np.random.default_rng(2000 + i)
        res = run_soma(sphere, low, high, strategy, rng.uniform(low, high, (pop_size, DIM)), rng,
                       maxfes=pop_size + 3 * cost_round)
        assert res["rounds"] == 3 and res["fes"] == pop_size + 3 * cost_round, f"{strategy}: CFE nesedí"

    # 5) po prvním kole All-To-Best není nejlepší nalezená fitness horší než v počáteční populaci
    rng = np.random.default_rng(7)
    init = rng.uniform(low, high, (10, DIM))
    res = run_soma(sphere, low, high, "All-To-Best", init, np.random.default_rng(1), maxfes=10 + round_cost("All-To-Best", 10))
    assert res["best_f"] <= sphere(init).min()


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------


def make_run_seeds(seed: int) -> dict[str, list[np.random.SeedSequence]]:
    """Pro každou funkci RUNS seedů; stejný seed -> stejná počáteční populace."""
    problem_seeds = np.random.SeedSequence(seed).spawn(len(PROBLEMS))
    return {name: ps.spawn(RUNS) for name, ps in zip(PROBLEMS, problem_seeds)}


def initial_population(run_seed: np.random.SeedSequence, low: float, high: float, pop_size: int) -> np.ndarray:
    """Prvních `pop_size` řádků jedné společné populace: strategie se stejným NP startují ze stejných bodů."""
    max_np = max(max(STRATEGIES.values()), pop_size)
    return np.random.default_rng(run_seed).uniform(low, high, (max_np, DIM))[:pop_size]


def strategy_rng(run_seed: np.random.SeedSequence, index: int) -> np.random.Generator:
    """Generátor strategie s daným pořadím v běhu; stateless (na rozdíl od opakovaného spawn())."""
    child = np.random.SeedSequence(run_seed.entropy, spawn_key=(*run_seed.spawn_key, index))
    return np.random.default_rng(child)


def run_experiment() -> dict:
    """Pro každou funkci a běh: stejná počáteční populace pro strategie (viz initial_population)."""
    run_seeds = make_run_seeds(SEED)
    results: dict = {}
    for name, (func, low, high) in PROBLEMS.items():
        results[name] = {s: [] for s in STRATEGIES}
        for run_seed in run_seeds[name]:
            for k, (strategy, pop_size) in enumerate(STRATEGIES.items()):
                rng = strategy_rng(run_seed, k)
                init_pos = initial_population(run_seed, low, high, pop_size)
                results[name][strategy].append(run_soma(func, low, high, strategy, init_pos, rng))
    return results


def mann_whitney_p(a: np.ndarray, b: np.ndarray) -> float:
    """Oboustranný Mann-Whitneyův U test (normální aproximace s opravou na shody, bez scipy)."""
    n1, n2 = len(a), len(b)
    n = n1 + n2
    _, inverse, counts = np.unique(np.concatenate([a, b]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]  # průměrné pořadí při shodách
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    tie_term = np.sum(counts**3 - counts) / (n * (n - 1))
    sigma = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie_term))
    if sigma == 0:
        return 1.0
    z = (abs(u1 - n1 * n2 / 2.0) - 0.5) / sigma  # s opravou na spojitost
    return math.erfc(max(z, 0.0) / math.sqrt(2.0))


def write_statistics(results: dict) -> list[dict]:
    rows = []
    for problem, by_strategy in results.items():
        for strategy, runs in by_strategy.items():
            finals = np.array([r["best_f"] for r in runs])
            to_target = np.array([fes_to_target(r) for r in runs])
            reached = int(np.sum(~np.isnan(to_target)))
            rows.append(
                {
                    "function": problem,
                    "strategy": strategy,
                    "pop_size": STRATEGIES[strategy],
                    "best": finals.min(),
                    "median": float(np.median(finals)),
                    "mean": finals.mean(),
                    "std": finals.std(),
                    "worst": finals.max(),
                    "reached_target": f"{reached}/{RUNS}",
                    "mean_fes_to_target": float(np.nanmean(to_target)) if reached else float("nan"),
                    "mean_rounds": float(np.mean([r["rounds"] for r in runs])),
                    "resampled_percent": 100.0 * float(np.mean([r["resampled_ratio"] for r in runs])),
                    "maxfes": MAXFES,
                }
            )
    _write_csv(STATISTICS_CSV_PATH, rows)
    return rows


SIGNIFICANCE_PAIRS = list(combinations(STRATEGIES, 2))


def write_significance(results: dict) -> list[dict]:
    """Párové porovnání strategií (finální nejlepší fitness, 30 běhů) s Holmovou korekcí."""
    rows = []
    for problem, by_strategy in results.items():
        finals = {s: np.array([r["best_f"] for r in by_strategy[s]]) for s in STRATEGIES}
        for a, b in SIGNIFICANCE_PAIRS:
            med_a, med_b = np.median(finals[a]), np.median(finals[b])
            rows.append(
                {
                    "function": problem,
                    "strategy_a": a,
                    "strategy_b": b,
                    "median_a": float(med_a),
                    "median_b": float(med_b),
                    "p_value": mann_whitney_p(finals[a], finals[b]),
                    "lower_median": a if med_a < med_b else b if med_b < med_a else "=",
                }
            )
    order = np.argsort([r["p_value"] for r in rows])
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(rows) - rank) * rows[idx]["p_value"]))
        rows[idx]["p_holm"] = running
    _write_csv(SIGNIFICANCE_CSV_PATH, rows)
    return rows


def _write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


# ---------------------------------------------------------------------------
# Grafy
# ---------------------------------------------------------------------------

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e6e5e1"
COLORS = {"All-To-Best": "#2a78d6", "All-To-Random": "#eb6834", "All-To-All": "#1baf7a"}
LOG_FLOOR = 1e-300  # kvůli logaritmické ose (Sphere může podtéct na přesnou 0)
# Rastrigin a Schwefel se trefují přesně do 0 -> v grafu konvergence se hodnoty pod 1e-12 zobrazí na 1e-12
CONVERGENCE_FLOOR = {"Sphere": LOG_FLOOR, "Rosenbrock": LOG_FLOOR, "Rastrigin": 1e-12, "Schwefel": 1e-12}
LOG_BOXPLOT = {"Sphere", "Rosenbrock"}


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY)
    ax.grid(True, which="major", color=GRID, linewidth=1.0, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def sparse_log_ticks(ax: plt.Axes, max_ticks: int = 7) -> None:
    """Při velmi širokém rozsahu osy (desítky řádů) popisky po každých několika řádech."""
    low, high = ax.get_ylim()
    decades = math.log10(high) - math.log10(low)
    if decades > max_ticks:
        ax.yaxis.set_major_locator(LogLocator(base=10.0 ** math.ceil(decades / max_ticks)))
        ax.yaxis.set_minor_locator(NullLocator())


def legend(fig: plt.Figure, handles: list) -> None:
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, labelcolor=INK, fontsize=10,
               bbox_to_anchor=(0.5, 0.0))


def plot_convergence(results: dict) -> None:
    """Medián nejlepší fitness (a mezikvartilové pásmo) přes FES, logaritmická osa."""
    grid = np.linspace(max(STRATEGIES.values()), MAXFES, 500)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor=SURFACE)
    for ax, (problem, by_strategy) in zip(axes.ravel(), results.items()):
        for strategy, runs in by_strategy.items():
            curves = np.maximum(np.array([best_at(r, grid) for r in runs]), CONVERGENCE_FLOOR[problem])
            q1, med, q3 = np.percentile(curves, [25, 50, 75], axis=0)
            ax.fill_between(grid, q1, q3, color=COLORS[strategy], alpha=0.10, linewidth=0)
            ax.plot(grid, med, color=COLORS[strategy], linewidth=2)
        ax.set_yscale("log")
        ax.set_xlim(0, MAXFES)
        sparse_log_ticks(ax)
        style_axes(ax, f"{problem} (D={DIM})", "Počet ohodnocení (FES)", "Nejlepší fitness")
    legend(fig, [plt.Line2D([], [], color=COLORS[s], linewidth=2, label=f"{s} (NP = {n})") for s, n in STRATEGIES.items()])
    fig.suptitle(f"Konvergence SOMA: medián a mezikvartilové pásmo z {RUNS} běhů", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(CONVERGENCE_PLOT_PATH, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_boxplot(results: dict) -> None:
    """Rozdělení finální nejlepší fitness z RUNS běhů (jednotlivé běhy jako body)."""
    jitter = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor=SURFACE)
    for ax, (problem, by_strategy) in zip(axes.ravel(), results.items()):
        for pos, (strategy, runs) in enumerate(by_strategy.items(), start=1):
            finals = np.maximum([r["best_f"] for r in runs], LOG_FLOOR)
            ax.boxplot(finals, positions=[pos], widths=0.5, patch_artist=True, showfliers=False,
                       medianprops={"color": INK, "linewidth": 2},
                       whiskerprops={"color": COLORS[strategy], "linewidth": 1.5},
                       capprops={"color": COLORS[strategy], "linewidth": 1.5},
                       boxprops={"facecolor": COLORS[strategy], "alpha": 0.25, "edgecolor": COLORS[strategy]})
            ax.scatter(pos + jitter.uniform(-0.15, 0.15, len(finals)), finals, s=40, color=COLORS[strategy],
                       edgecolor=SURFACE, linewidth=1.2, zorder=3)
        if problem in LOG_BOXPLOT:
            ax.set_yscale("log")
            sparse_log_ticks(ax)
        ax.set_xticks(range(1, len(by_strategy) + 1), list(by_strategy))
        style_axes(ax, f"{problem} (D={DIM})", "", f"Finální nejlepší fitness po {MAXFES:,} FES".replace(",", " "))
    fig.suptitle(f"Finální řešení SOMA: {RUNS} nezávislých běhů (box = kvartily, čára = medián)", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(BOXPLOT_PATH, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    self_check()
    print("Kontrola funkčnosti: OK")

    results = run_experiment()
    for by_strategy in results.values():
        for runs in by_strategy.values():
            assert all(r["fes"] == MAXFES for r in runs), "některý běh nespotřeboval přesně MAXFES"
    rows = write_statistics(results)
    sig_rows = write_significance(results)
    plot_convergence(results)
    plot_boxplot(results)

    print(f"{'Funkce':<12}{'Strategie':<15}{'NP':>4}{'best':>11}{'median':>11}{'mean':>11}{'std':>11}"
          f"{'cíl':>8}{'FES do cíle':>13}{'kol':>7}{'přegen %':>10}")
    for r in rows:
        print(f"{r['function']:<12}{r['strategy']:<15}{r['pop_size']:>4}{r['best']:>11.3e}{r['median']:>11.3e}"
              f"{r['mean']:>11.3e}{r['std']:>11.3e}{r['reached_target']:>8}{r['mean_fes_to_target']:>13.0f}"
              f"{r['mean_rounds']:>7.1f}{r['resampled_percent']:>10.2f}")
    print("\nMann-Whitney (finální fitness, oboustranný p, Holmova korekce):")
    for s in sig_rows:
        print(f"{s['function']:<12}{s['strategy_a']} vs {s['strategy_b']}: p = {s['p_value']:.2g}, "
              f"Holm {s['p_holm']:.2g}  (nižší medián: {s['lower_median']})")


if __name__ == "__main__":
    main()
