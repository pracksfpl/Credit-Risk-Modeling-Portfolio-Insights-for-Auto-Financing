"""Rebuild every result in the repository:  python run_pipeline.py

Data -> features -> models -> analysis -> figures -> dashboard -> report ->
slides -> README results. The same seed gives the same outputs every time.
"""

import time

from src import (evaluate, export_powerbi, features, generate_data, portfolio,
                 readme, report, slides, train, visualize)

STEPS = [
    ("Generate synthetic data", generate_data),
    ("Engineer features", features),
    ("Train models", train),
    ("Evaluate on the 2024 test vintage", evaluate),
    ("Analyze the portfolio", portfolio),
    ("Draw figures", visualize),
    ("Build the Power BI project", export_powerbi),
    ("Write the technical report", report),
    ("Build the slides", slides),
    ("Update the README results", readme),
]


def main():
    start = time.time()
    for number, (name, module) in enumerate(STEPS, 1):
        print(f"[{number}/{len(STEPS)}] {name}", flush=True)
        module.main()
    print(f"Done in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
