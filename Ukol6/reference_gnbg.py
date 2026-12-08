"""Originální (nevektorizovaná) třída GNBG z referenčního repozitáře, beze změny, a její napojení na experiment.

Třída `GNBG` je doslovná kopie ze souboru GNBG_instances.py (řádky 44-104) z
https://github.com/TBU-AILab/LLMdesignedEA-comp/tree/main/codes/GNBG-Python . Ohodnocuje body po jednom a sama
počítá FE (self.FE), nejlepší nalezenou hodnotu (BestFoundResult) a FE prvního dosažení prahu (AcceptanceReachPoint).

`ReferenceProblem` je `Problem` z gnbg.py, jehož `values` volá `GNBG.fitness` po jednom bodu; evidence běhu (Run),
algoritmy i semínka zůstávají stejné. Parametry instance se berou z instances/f<N>.npz (beze ztráty převedené z .mat).
"""

from __future__ import annotations

import copy

import numpy as np

from gnbg import INSTANCE_DIR, Problem

class GNBG:
    def __init__(self, MaxEvals, AcceptanceThreshold, Dimension, CompNum, MinCoordinate, MaxCoordinate, CompMinPos, CompSigma, CompH, Mu, Omega, Lambda, RotationMatrix, OptimumValue, OptimumPosition):
        self.MaxEvals = MaxEvals
        self.AcceptanceThreshold = AcceptanceThreshold
        self.Dimension = Dimension
        self.CompNum = CompNum
        self.MinCoordinate = MinCoordinate
        self.MaxCoordinate = MaxCoordinate
        self.CompMinPos = CompMinPos
        self.CompSigma = CompSigma
        self.CompH = CompH
        self.Mu = Mu
        self.Omega = Omega
        self.Lambda = Lambda
        self.RotationMatrix = RotationMatrix
        self.OptimumValue = OptimumValue
        self.OptimumPosition = OptimumPosition
        self.FEhistory = []
        self.FE = 0
        self.AcceptanceReachPoint = np.inf
        self.BestFoundResult = np.inf

    def fitness(self, X):
        if len(X.shape)<2:
            X = X.reshape(1,-1)
        SolutionNumber = X.shape[0]
        result = np.nan * np.ones(SolutionNumber)
        for jj in range(SolutionNumber):
            x = X[jj, :].reshape(-1, 1)  # Ensure column vector
            f = np.nan * np.ones(self.CompNum)
            for k in range(self.CompNum):
                if len(self.RotationMatrix.shape) == 3:
                    rotation_matrix = self.RotationMatrix[:, :, k]
                else:
                    rotation_matrix = self.RotationMatrix

                a = self.transform((x - self.CompMinPos[k, :].reshape(-1, 1)).T @ rotation_matrix.T, self.Mu[k, :], self.Omega[k, :])
                b = self.transform(rotation_matrix @ (x - self.CompMinPos[k, :].reshape(-1, 1)), self.Mu[k, :], self.Omega[k, :])
                val = self.CompSigma[k] + (a @ np.diag(self.CompH[k, :]) @ b) ** self.Lambda[k]
                f[k] = val[0, 0]

            result[jj] = np.min(f)
            if self.FE > (self.MaxEvals-1):
                return result
            self.FE += 1
            self.FEhistory = np.append(self.FEhistory, result[jj])
            if self.BestFoundResult > result[jj]:
                self.BestFoundResult = result[jj]
            if abs(self.FEhistory[self.FE-1] - self.OptimumValue) < self.AcceptanceThreshold and np.isinf(self.AcceptanceReachPoint):
                self.AcceptanceReachPoint = self.FE
        return result

    def transform(self, X, Alpha, Beta):
        Y = X.copy()
        tmp = (X > 0)
        Y[tmp] = np.log(X[tmp])
        Y[tmp] = np.exp(Y[tmp] + Alpha[0] * (np.sin(Beta[0] * Y[tmp]) + np.sin(Beta[1] * Y[tmp])))
        tmp = (X < 0)
        Y[tmp] = np.log(-X[tmp])
        Y[tmp] = -np.exp(Y[tmp] + Alpha[1] * (np.sin(Beta[2] * Y[tmp]) + np.sin(Beta[3] * Y[tmp])))
        return Y


def make_reference(index: int) -> GNBG:
    """Instance GNBG z původní třídy (parametry se stejným tvarem polí jako po načtení z .mat)."""
    d = np.load(INSTANCE_DIR / f"f{index}.npz")
    return GNBG(int(d["max_evals"]), float(d["threshold"]), int(d["dim"]), int(d["comp_num"]), float(d["low"]),
                float(d["high"]), d["comp_min_pos"], d["comp_sigma"], d["comp_h"], d["mu"], d["omega"], d["lam"],
                d["rotation"], float(d["optimum_value"]), d["optimum_position"])


class ReferenceProblem(Problem):
    """Problem, jehož hodnoty počítá originální GNBG.fitness (bod po bodu)."""

    ref: GNBG

    @classmethod
    def wrap(cls, problem: Problem, index: int) -> "ReferenceProblem":
        wrapped = copy.copy(problem)
        wrapped.__class__ = cls
        wrapped.ref = make_reference(index)
        wrapped.ref.MaxEvals = problem.max_evals  # případné přepsání rozpočtu (rychlý test)
        return wrapped

    def values(self, x: np.ndarray) -> np.ndarray:
        return np.array([self.ref.fitness(row)[0] for row in np.atleast_2d(x)])
