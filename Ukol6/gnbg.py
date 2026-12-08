"""GNBG: vektorizovaná implementace instancí a evidence jednoho běhu (FES, zastavení, historie).

Vzorec shodný s referenčním kódem (GNBG_instances.py, třída GNBG): pro každou komponentu k

    u      = R_k (x - c_k)
    T(u_j) = sign(u_j) * exp(ln|u_j| + alpha_s * (sin(beta_a ln|u_j|) + sin(beta_b ln|u_j|)))
             (pro u_j > 0 alpha = Mu[k,0], beta = Omega[k,0:2]; pro u_j < 0 alpha = Mu[k,1], beta = Omega[k,2:4];
              T(0) = 0)
    f_k(x) = sigma_k + (sum_j H_kj T(u_j)^2) ^ lambda_k
    f(x)   = min_k f_k(x)

Referenční kód ohodnocuje body po jednom v Pythonu (40-200 us na bod); tady se ohodnotí celá dávka
najednou. Shoda s referenčním kódem je ověřena skriptem verify_gnbg.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

INSTANCE_DIR = Path(__file__).parent / "instances"
GRID_POINTS = 1000  # počet kontrolních bodů historie (rovnoměrně po max_evals / GRID_POINTS)


@dataclass
class Problem:
    """Parametry jedné instance GNBG a její (bezstavové) ohodnocení."""

    name: str
    max_evals: int
    threshold: float
    dim: int
    low: float
    high: float
    optimum_value: float
    optimum_position: np.ndarray
    comp_min_pos: np.ndarray  # (K, D)
    comp_sigma: np.ndarray  # (K,)
    comp_h: np.ndarray  # (K, D)
    mu: np.ndarray  # (K, 2)
    omega: np.ndarray  # (K, 4)
    lam: np.ndarray  # (K,)
    rotation: np.ndarray  # (K, D, D); R_k

    @classmethod
    def load(cls, index: int) -> "Problem":
        d = np.load(INSTANCE_DIR / f"f{index}.npz")
        k, dim = int(d["comp_num"]), int(d["dim"])
        rot = d["rotation"]
        # f1-f15: jedna matice (D, D) pro všechny komponenty; f16-f24: (D, D, K)
        rotation = np.broadcast_to(rot, (k, dim, dim)) if rot.ndim == 2 else np.moveaxis(rot, 2, 0)
        return cls(
            name=f"f{index}",
            max_evals=int(d["max_evals"]),
            threshold=float(d["threshold"]),
            dim=dim,
            low=float(d["low"]),
            high=float(d["high"]),
            optimum_value=float(d["optimum_value"]),
            optimum_position=d["optimum_position"].reshape(-1),
            comp_min_pos=d["comp_min_pos"].reshape(k, dim),
            comp_sigma=d["comp_sigma"].reshape(k),
            comp_h=d["comp_h"].reshape(k, dim),
            mu=d["mu"].reshape(k, 2),
            omega=d["omega"].reshape(k, 4),
            lam=d["lam"].reshape(k),
            rotation=np.ascontiguousarray(rotation),
        )

    def values(self, x: np.ndarray) -> np.ndarray:
        """Hodnoty účelové funkce pro body x tvaru (n, D) -> (n,). Bez počítání ohodnocení."""
        x = np.atleast_2d(x)
        best = np.full(len(x), np.inf)
        for k in range(len(self.comp_sigma)):
            u = (x - self.comp_min_pos[k]) @ self.rotation[k].T  # řádky = R (x - c)
            pos = u > 0
            mag = np.abs(u)
            ln = np.log(np.where(mag > 0, mag, 1.0))  # u = 0 -> ln = 0, výsledek se vynuluje přes sign
            alpha = np.where(pos, self.mu[k, 0], self.mu[k, 1])
            beta_a = np.where(pos, self.omega[k, 0], self.omega[k, 2])
            beta_b = np.where(pos, self.omega[k, 1], self.omega[k, 3])
            t = np.sign(u) * np.exp(ln + alpha * (np.sin(beta_a * ln) + np.sin(beta_b * ln)))
            f_k = self.comp_sigma[k] + ((t * t) @ self.comp_h[k]) ** self.lam[k]
            best = np.minimum(best, f_k)
        return best


class Run:
    """Jeden běh optimalizátoru: počítá ohodnocení, hlídá rozpočet a práh, ukládá historii.

    Zastavení: vyčerpání `max_evals` ohodnocení NEBO nejlepší chyba (f - optimum) < threshold. Při dosažení
    prahu se ohodnocení počítají jen do prvního bodu, který práh splnil; `done` je pak True.
    Chyba se vždy udává jako max(f - optimum, 0).
    """

    def __init__(self, problem: Problem, grid_points: int = GRID_POINTS) -> None:
        self.problem = problem
        self.dim, self.low, self.high = problem.dim, problem.low, problem.high
        self.max_evals = problem.max_evals
        self.fes = 0
        self.done = False
        self.hit_fes = float("nan")  # FES prvního bodu s chybou < threshold
        self.best_f = np.inf
        self.best_x = np.zeros(problem.dim)
        # historie: nejlepší chyba po k * max_evals / grid_points ohodnoceních, k = 1..grid_points
        self.grid_fes = np.maximum(1, np.arange(1, grid_points + 1) * self.max_evals // grid_points)
        self.grid_error = np.full(grid_points, np.inf)

    @property
    def best_error(self) -> float:
        return max(self.best_f - self.problem.optimum_value, 0.0)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Ohodnotí body x (n, D); vrací pole délky n. Neohodnocené body (po konci rozpočtu) mají hodnotu +inf."""
        x = np.atleast_2d(x)
        out = np.full(len(x), np.inf)
        m = min(len(x), self.max_evals - self.fes)
        if self.done or m <= 0:
            self.done = True
            return out
        f = self.problem.values(x[:m])
        best_after = np.minimum(np.minimum.accumulate(f), self.best_f)  # nejlepší hodnota po každém z m ohodnocení
        error_after = np.maximum(best_after - self.problem.optimum_value, 0.0)
        hit = np.flatnonzero(error_after < self.problem.threshold)
        counted = int(hit[0]) + 1 if hit.size else m  # při dosažení prahu se počítá jen do prvního zásahu

        lo = np.searchsorted(self.grid_fes, self.fes, side="right")
        hi = np.searchsorted(self.grid_fes, self.fes + counted, side="right")
        self.grid_error[lo:hi] = error_after[self.grid_fes[lo:hi] - self.fes - 1]

        k = int(np.argmin(f[:counted]))
        if f[k] < self.best_f:
            self.best_f, self.best_x = float(f[k]), x[k].copy()
        self.fes += counted
        out[:m] = f
        if hit.size:
            self.hit_fes = float(self.fes)
            self.done = True
        elif self.fes >= self.max_evals:
            self.done = True
        return out

    def finish(self) -> None:
        """Doplní historii po konci běhu (chyba zůstává na poslední nejlepší hodnotě)."""
        start = np.searchsorted(self.grid_fes, self.fes, side="right")
        self.grid_error[start:] = self.best_error
        self.done = True
