"""Deset algoritmů z úkolů 2-5 nad společným rozhraním `gnbg.Run` (rozpočet FES a zastavení hlídá Run).

  GA        real-valued GA (Ukol 2, Real-Gauss): pořadová selekce, 1bodové křížení, Gaussova mutace, elitismus
  DE        DE/rand/1/bin, DE/best/1/bin, jDE (Ukol 3)
  PSO       PSO-1 (w 0,8->0,3, c=2, hvězda), PSO-2 (w=0,7, c=1,496, hvězda), PSO-3 (w=0,7, c=1,496, kruh N=3) (Ukol 4)
  SOMA      All-To-Best, All-To-Random, All-To-All (Ukol 5)

Parametry zůstávají z původních úkolů (NP, F, CR, c1, c2, w, PathLength, Step, PRT, ...); mění se jen
dimenze a meze (D = 30, [-100, 100]) a ukončení (max_evals nebo chyba < 1e-8, řeší Run).

Každý algoritmus má podpis  f(run, init_pop, rng) -> None; výsledek (historie, nejlepší bod) je v objektu `run`.
`init_pop` má tvar (50, D); algoritmus použije prvních NP řádků, takže všechny algoritmy startují z týchž bodů.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable

import numpy as np

from gnbg import Run

# ---------------------------------------------------------------------------
# GA (real-valued, Ukol 2)
# ---------------------------------------------------------------------------

GA_NP = 50
GA_ELITE_FRACTION = 0.1
GA_CROSSOVER_PROBABILITY = 0.9
GA_SIGMA = 0.05  # směrodatná odchylka Gaussovy mutace relativně k šířce oblasti
GA_GENE_MUTATION = 0.1  # pravděpodobnost mutace jednoho genu


def run_ga(run: Run, init_pop: np.ndarray, rng: np.random.Generator) -> None:
    dim, width = run.dim, run.high - run.low
    pop = init_pop[:GA_NP].copy()
    fit = run.evaluate(pop)
    n_elite = max(1, int(round(GA_ELITE_FRACTION * GA_NP)))
    n_children = GA_NP - n_elite
    n_parents = n_children + n_children % 2
    while not run.done:
        order = np.argsort(fit)
        elite, elite_fit = pop[order[:n_elite]], fit[order[:n_elite]]
        # pořadová selekce (minimalizace): nejhorší jedinec má pořadí 1
        ranks = np.empty(GA_NP)
        ranks[np.argsort(-fit)] = np.arange(1, GA_NP + 1)
        parents = pop[rng.choice(GA_NP, size=n_parents, p=ranks / ranks.sum())]
        # jednobodové křížení po dvojicích (2k, 2k+1) podél osy dimenzí
        pairs = parents.reshape(-1, 2, dim)
        do_cross = rng.random(len(pairs)) < GA_CROSSOVER_PROBABILITY
        point = rng.integers(1, dim, len(pairs))
        tail = (np.arange(dim)[None, :] >= point[:, None]) & do_cross[:, None]
        a, b = pairs[:, 0], pairs[:, 1]
        children = np.stack([np.where(tail, b, a), np.where(tail, a, b)], axis=1).reshape(-1, dim)[:n_children]
        # Gaussova mutace genů
        mask = rng.random(children.shape) < GA_GENE_MUTATION
        mutated = np.clip(children + rng.normal(0.0, GA_SIGMA * width, children.shape), run.low, run.high)
        children = np.where(mask, mutated, children)
        child_fit = run.evaluate(children)
        pop = np.vstack([elite, children])
        fit = np.concatenate([elite_fit, child_fit])


# ---------------------------------------------------------------------------
# DE (Ukol 3)
# ---------------------------------------------------------------------------

DE_NP = 50
DE_F, DE_CR = 0.5, 0.8  # pevné parametry rand/1 a best/1
JDE_TAU1 = JDE_TAU2 = 0.1
JDE_F_INIT, JDE_F_MIN, JDE_F_MAX = 0.5, 0.1, 0.9
JDE_CR_INIT = 0.9


def distinct_indices(rng: np.random.Generator, pop_size: int, count: int) -> np.ndarray:
    """Pro každého jedince `count` navzájem různých indexů různých od jeho vlastního; tvar (pop_size, count)."""
    perm = np.argsort(rng.random((pop_size, pop_size)), axis=1)
    own = np.arange(pop_size)[:, None]
    order = np.argsort((perm == own).astype(int), axis=1, kind="stable")  # vlastní index na konec řádku
    return np.take_along_axis(perm, order, axis=1)[:, :count]


def run_de(run: Run, init_pop: np.ndarray, rng: np.random.Generator, variant: str) -> None:
    pop = init_pop[:DE_NP].copy()
    fit = run.evaluate(pop)
    f_i = np.full(DE_NP, JDE_F_INIT)
    cr_i = np.full(DE_NP, JDE_CR_INIT)
    while not run.done:
        if variant == "jde":  # samoadaptace F a CR (s pravděpodobností tau se přegenerují)
            f_trial = np.where(rng.random(DE_NP) < JDE_TAU1, JDE_F_MIN + (JDE_F_MAX - JDE_F_MIN) * rng.random(DE_NP), f_i)
            cr_trial = np.where(rng.random(DE_NP) < JDE_TAU2, rng.random(DE_NP), cr_i)
        else:
            f_trial, cr_trial = np.full(DE_NP, DE_F), np.full(DE_NP, DE_CR)
        if variant == "best1":
            r1, r2 = distinct_indices(rng, DE_NP, 2).T
            mutant = pop[np.argmin(fit)][None, :] + f_trial[:, None] * (pop[r1] - pop[r2])
        else:  # rand1 i jDE
            r1, r2, r3 = distinct_indices(rng, DE_NP, 3).T
            mutant = pop[r1] + f_trial[:, None] * (pop[r2] - pop[r3])
        out = (mutant < run.low) | (mutant > run.high)  # souřadnice mimo meze: náhodně zpět do oblasti
        mutant = np.where(out, rng.uniform(run.low, run.high, mutant.shape), mutant)
        mask = rng.random(pop.shape) < cr_trial[:, None]  # binomické křížení, aspoň jeden gen z mutanta
        mask[np.arange(DE_NP), rng.integers(0, run.dim, DE_NP)] = True
        trial = np.where(mask, mutant, pop)
        trial_fit = run.evaluate(trial)
        better = trial_fit <= fit  # neohodnocené body mají +inf -> nikdy nenahradí rodiče
        pop[better], fit[better] = trial[better], trial_fit[better]
        if variant == "jde":
            f_i[better], cr_i[better] = f_trial[better], cr_trial[better]


# ---------------------------------------------------------------------------
# PSO (Ukol 4)
# ---------------------------------------------------------------------------

PSO_NP = 50
PSO_VMAX_RATIO = 0.2
C_CLERC = 1.49618


def ring_neighbors(pop_size: int, n: int) -> np.ndarray:
    """Sousedství kruhu podle ID: indexy i-n .. i+n (modulo NP), tvar (pop_size, 2n + 1)."""
    return (np.arange(pop_size)[:, None] + np.arange(-n, n + 1)[None, :]) % pop_size


def guide_positions(pbest_x: np.ndarray, pbest_f: np.ndarray, ring: np.ndarray | None) -> np.ndarray:
    """Pozice 'gBest' pro každou částici: nejlepší pBest v celém roji, resp. v jejím sousedství."""
    if ring is None:
        return np.broadcast_to(pbest_x[np.argmin(pbest_f)], pbest_x.shape)
    winner = ring[np.arange(len(pbest_f)), np.argmin(pbest_f[ring], axis=1)]
    return pbest_x[winner]


def run_pso(
    run: Run, init_pop: np.ndarray, rng: np.random.Generator, w_start: float, w_end: float, c: float, neighborhood: int | None
) -> None:
    dim = run.dim
    vmax = PSO_VMAX_RATIO * (run.high - run.low)
    ring = None if neighborhood is None else ring_neighbors(PSO_NP, neighborhood)
    pos = init_pop[:PSO_NP].copy()
    vel = np.zeros_like(pos)
    pbest_x = pos.copy()
    pbest_f = run.evaluate(pos)
    for _ in range(50 * run.max_evals // PSO_NP):  # pojistka proti nekonečné smyčce
        if run.done:
            break
        w = w_start - (w_start - w_end) * run.fes / run.max_evals  # lineárně podle spotřebovaných FES
        guide = guide_positions(pbest_x, pbest_f, ring)
        r1, r2 = rng.random((PSO_NP, dim)), rng.random((PSO_NP, dim))
        vel = np.clip(w * vel + c * r1 * (pbest_x - pos) + c * r2 * (guide - pos), -vmax, vmax)
        pos = pos + vel
        # částice mimo oblast zůstávají v roji, ale neohodnocují se (pBest se neaktualizuje)
        inside = np.flatnonzero(np.all((pos >= run.low) & (pos <= run.high), axis=1))
        if inside.size:
            f_new = run.evaluate(pos[inside])
            better = f_new < pbest_f[inside]
            upd = inside[better]
            pbest_x[upd], pbest_f[upd] = pos[upd], f_new[better]


# ---------------------------------------------------------------------------
# SOMA (Ukol 5)
# ---------------------------------------------------------------------------

SOMA_PATH_LENGTH = 3.0
SOMA_STEP = 0.11
SOMA_PRT = 0.3
SOMA_NP = {"All-To-Best": 25, "All-To-Random": 25, "All-To-All": 10}


def make_prt_vector(rng: np.random.Generator, shape: tuple[int, ...], prt: float = SOMA_PRT) -> np.ndarray:
    """PRTVector: 1, pokud rand < PRT; aspoň jedna složka na cestu je vždy 1."""
    vec = np.atleast_2d(rng.random(shape) < prt)
    empty = np.flatnonzero(~vec.any(axis=-1))
    if empty.size:
        vec[empty, rng.integers(0, vec.shape[-1], size=empty.size)] = True
    return vec.reshape(shape).astype(float)


def run_soma(run: Run, init_pop: np.ndarray, rng: np.random.Generator, strategy: str) -> None:
    pop_size, dim = SOMA_NP[strategy], run.dim
    t = SOMA_STEP * np.arange(1, int(math.floor(SOMA_PATH_LENGTH / SOMA_STEP + 1e-9)) + 1)  # t = Step, 2 Step, ..., PathLength
    pos = init_pop[:pop_size].copy()
    cost = run.evaluate(pos)

    def path(start: np.ndarray, leader: np.ndarray, prt_vec: np.ndarray) -> np.ndarray:
        """Body cesty ze startu k leaderovi, mimo oblast se složka přegeneruje rovnoměrně v oblasti."""
        points = start[..., None, :] + (leader - start)[..., None, :] * t[:, None] * prt_vec[..., None, :]
        outside = (points < run.low) | (points > run.high)
        if outside.any():
            points[outside] = rng.uniform(run.low, run.high, int(outside.sum()))
        return points.reshape(-1, dim)

    while not run.done:
        if strategy == "All-To-All":
            new_pos, new_cost = pos.copy(), cost.copy()
            for i in range(pop_size):
                leaders = np.delete(pos, i, axis=0)  # všichni ostatní v původní (startovní) poloze
                points = path(np.broadcast_to(pos[i], leaders.shape), leaders, make_prt_vector(rng, leaders.shape))
                c = run.evaluate(points)
                k = int(np.argmin(c))
                if c[k] < new_cost[i]:
                    new_pos[i], new_cost[i] = points[k], c[k]
                if run.done:
                    break
            pos, cost = new_pos, new_cost  # pozice se uplatní až po migraci všech jedinců
        else:
            leader = int(np.argmin(cost)) if strategy == "All-To-Best" else int(rng.integers(pop_size))
            for i in range(pop_size):
                if i == leader:
                    continue
                points = path(pos[i], pos[leader], make_prt_vector(rng, (dim,)))
                c = run.evaluate(points)
                k = int(np.argmin(c))
                if c[k] < cost[i]:
                    pos[i], cost[i] = points[k], c[k]
                if run.done:
                    break


# ---------------------------------------------------------------------------
# Registr algoritmů (pořadí = pořadí řádků v tabulce)
# ---------------------------------------------------------------------------

ALGORITHMS: dict[str, Callable[[Run, np.ndarray, np.random.Generator], None]] = {
    "GA (real, Gauss)": run_ga,
    "DE/rand/1/bin": partial(run_de, variant="rand1"),
    "DE/best/1/bin": partial(run_de, variant="best1"),
    "jDE": partial(run_de, variant="jde"),
    "PSO-1": partial(run_pso, w_start=0.8, w_end=0.3, c=2.0, neighborhood=None),
    "PSO-2": partial(run_pso, w_start=0.7, w_end=0.7, c=C_CLERC, neighborhood=None),
    "PSO-3": partial(run_pso, w_start=0.7, w_end=0.7, c=C_CLERC, neighborhood=3),
    "SOMA All-To-Best": partial(run_soma, strategy="All-To-Best"),
    "SOMA All-To-Random": partial(run_soma, strategy="All-To-Random"),
    "SOMA All-To-All": partial(run_soma, strategy="All-To-All"),
}

INIT_POP_SIZE = 50  # společná počáteční populace; algoritmy použijí prvních NP řádků
