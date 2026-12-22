"""Rebuild every result in the repository:  python run_pipeline.py

Data -> features -> market comparison -> models -> portfolio analysis ->
fair-lending check -> redraws -> figures -> dashboard -> report -> slides ->
README results.
The same seed gives the same outputs every time.
"""

import time

from src import (benchmarks, dashboard_preview, evaluate, export_powerbi,
                 fair_lending, features, generate_data, portfolio, readme, report,
                 robustness, slides, train, visualize)

STEPS = [
    ("Generate synthetic data", generate_data),
    ("Engineer features", features),
    ("Compare with published market figures", benchmarks),
    ("Train models", train),
    ("Evaluate on the 2024 test vintage", evaluate),
    ("Analyze the portfolio", portfolio),
    ("Check fair lending by age", fair_lending),
    ("Repeat the main results on new random portfolios", robustness),
    ("Draw figures", visualize),
    ("Build the Power BI project", export_powerbi),
    ("Draw a preview of the dashboard", dashboard_preview),
    ("Write the technical report", report),
    ("Build the slides", slides),
    ("Update the README results", readme),
]


def run_step(module, wait=3):
    """Run one step. If a file cannot be written, wait and try once more: Windows
    refuses while another program, such as an editor or Git, is reading the file."""
    try:
        module.main()
    except OSError as error:
        print(f"  {error}. Trying this step again.", flush=True)
        time.sleep(wait)
        module.main()


def main():
    start = time.time()
    for number, (name, module) in enumerate(STEPS, 1):
        print(f"[{number}/{len(STEPS)}] {name}", flush=True)
        run_step(module)
    print(f"Done in {time.time() - start:.0f} seconds.")


if __name__ == "__main__":
    main()
