"""Převede vybrané GNBG instance z původních .mat souborů do .npz (aby experiment stačil na numpy).

Zdroj dat: https://github.com/TBU-AILab/LLMdesignedEA-comp/tree/main/codes/GNBG-Python
(f1.mat ... f24.mat; Yazdani, Omidvar, Yazdani, Deb, Gandomi: GNBG, arXiv:2312.07083;
Gandomi, Yazdani, Omidvar, Deb: GNBG-Generated Test Suite, arXiv:2312.07034).

Použití (potřebuje scipy):  python convert_instances.py <adresář_s_mat_soubory> 11 12 20
"""

import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def convert(mat_path: Path, out_path: Path) -> None:
    g = loadmat(mat_path)["GNBG"]
    scalar = lambda key: np.array([item[0] for item in g[key].flatten()])[0, 0]  # noqa: E731
    array = lambda key: np.array(g[key][0, 0], dtype=np.float64)  # noqa: E731
    np.savez(
        out_path,
        max_evals=int(scalar("MaxEvals")),
        threshold=float(scalar("AcceptanceThreshold")),
        dim=int(scalar("Dimension")),
        comp_num=int(scalar("o")),
        low=float(scalar("MinCoordinate")),
        high=float(scalar("MaxCoordinate")),
        optimum_value=float(scalar("OptimumValue")),
        optimum_position=array("OptimumPosition"),
        comp_min_pos=array("Component_MinimumPosition"),
        comp_sigma=array("ComponentSigma"),
        comp_h=array("Component_H"),
        mu=array("Mu"),
        omega=array("Omega"),
        lam=array("lambda"),
        rotation=array("RotationMatrix"),
    )


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out_dir = Path(__file__).parent / "instances"
    out_dir.mkdir(exist_ok=True)
    for idx in map(int, sys.argv[2:]):
        convert(src / f"f{idx}.mat", out_dir / f"f{idx}.npz")
        data = np.load(out_dir / f"f{idx}.npz")
        print(f"f{idx}:", {k: (data[k].shape if data[k].ndim else data[k].item()) for k in data.files})
