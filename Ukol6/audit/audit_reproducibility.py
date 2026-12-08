"""Audit 4: reprodukovatelnost. Vybrané běhy se spočítají znovu od nuly (stejné seedy) a porovnají s uloženými výsledky bit po bitu."""
import sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from algorithms import ALGORITHMS
from run_experiment import execute, result_path

tmp = Path(tempfile.mkdtemp()); same = total = 0
for func, run in ((11, 7), (13, 12), (16, 20)):
    for idx, name in enumerate(ALGORITHMS):
        execute((func, idx, run, str(tmp), None))
        new, old = np.load(result_path(tmp, func, name, run)), np.load(result_path(ROOT / "results", func, name, run))
        ok = (np.array_equal(new["grid_error"], old["grid_error"]) and np.array_equal(new["best_x"], old["best_x"])
              and float(new["final_error"]) == float(old["final_error"]) and int(new["fes"]) == int(old["fes"]))
        total += 1; same += ok
        if not ok: print("ROZDÍL:", func, name, run)
print(f"přepočteno {total} běhů od nuly, bit po bitu shodných s uloženými: {same}/{total}")
assert same == total
