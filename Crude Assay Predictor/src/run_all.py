"""Run the whole project from raw spreadsheets to figures.

Usage:  python src/run_all.py [data folder]

The data folder holds one subfolder of assay spreadsheets per publisher
(equinor, exxonmobil, bp, totalenergies). See README.md.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))   # the src folder
TESTS = os.path.join("..", "tests", "test_project.py")
STEPS = [TESTS, "build_table.py", "evaluate.py", "uncertainty.py", "distillation.py", "decision.py",
         "robustness.py", "measurement.py", "price_check.py", "figures.py"]


def main():
    data = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "crude-assays"))
    for step in STEPS:
        print(f"\n===== {step}", flush=True)
        args = [] if step == TESTS else [data]
        # -B: no __pycache__ folders
        subprocess.run([sys.executable, "-B", os.path.join(HERE, step)] + args, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})


if __name__ == "__main__":
    main()
