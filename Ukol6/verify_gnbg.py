"""Ověří vektorizovaný GNBG (gnbg.py) proti referenční implementaci (GNBG_instances.py, třída GNBG).

Použití (potřebuje scipy; reference je repozitář s f*.mat a GNBG_instances.py):
    python verify_gnbg.py <adresář_s_referenčním_repozitářem> 11 12 20
Referenční třída se z GNBG_instances.py vyřízne (modul sám při importu načítá všech 24 instancí a nic jiného neexportuje).
"""

import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).parent))
from gnbg import Problem  # noqa: E402

repo = Path(sys.argv[1])
src = (repo / "GNBG_instances.py").read_text()
namespace = {"np": np}
exec(src[src.index("class GNBG"):src.index("# Get the current script's directory")], namespace)
GNBG = namespace["GNBG"]


def reference(index: int):
    g = loadmat(repo / f"f{index}.mat")["GNBG"]
    sc = lambda k: np.array([it[0] for it in g[k].flatten()])[0, 0]  # noqa: E731
    a = lambda k: np.array(g[k][0, 0])  # noqa: E731
    return GNBG(10**9, sc("AcceptanceThreshold"), sc("Dimension"), sc("o"), sc("MinCoordinate"), sc("MaxCoordinate"),
                a("Component_MinimumPosition"), np.array(g["ComponentSigma"][0, 0], dtype=np.float64), a("Component_H"),
                a("Mu"), a("Omega"), a("lambda"), a("RotationMatrix"), sc("OptimumValue"), a("OptimumPosition"))


rng = np.random.default_rng(12345)
for index in map(int, sys.argv[2:]):
    ref, mine = reference(index), Problem.load(index)
    d = mine.dim
    points = [
        rng.uniform(mine.low, mine.high, (1500, d)),  # uvnitř oblasti
        rng.uniform(3 * mine.low, 3 * mine.high, (300, d)),  # mimo oblast
        mine.optimum_position[None, :] + rng.normal(0, 1e-3, (200, d)),  # těsně kolem optima
        mine.optimum_position[None, :],  # přesně optimum
        mine.comp_min_pos,  # minima komponent: u = 0 ve všech souřadnicích (větev T(0) = 0)
    ]
    x = np.vstack(points)
    # souřadnice přesně na minimu komponenty -> část složek u rovna 0
    half = x[:50].copy(); half[:, : d // 2] = mine.comp_min_pos[0, : d // 2]
    x = np.vstack([x, half])
    f_ref = np.array([ref.fitness(row)[0] for row in x])
    f_mine = mine.values(x)
    rel = np.abs(f_ref - f_mine) / np.maximum(1.0, np.abs(f_ref))
    opt_pos = mine.values(mine.optimum_position[None, :])[0]
    print(f"f{index}: {len(x)} bodů, max relativní odchylka {rel.max():.2e}, "
          f"f(optimum_position) = {opt_pos:.10f} (optimum_value = {mine.optimum_value:.10f}), "
          f"min f na náhodných bodech - optimum = {f_mine.min() - mine.optimum_value:.3e}")
    assert rel.max() < 1e-9, "nesouhlasí s referencí"
    assert abs(opt_pos - mine.optimum_value) < 1e-8
    assert f_mine.min() >= mine.optimum_value - 1e-8
print("OK")
