"""Small shared helpers."""

import json
import time

import numpy as np
import pandas as pd

from src import config


def _plain(value):
    """Plain Python values. Ten digits are kept, because the ones after that can
    change with the number of processor cores."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    return float(f"{value:.10g}") if isinstance(value, float) else value


def write_text(path, text, tries=10):
    """Write a text file. Windows can refuse for a moment while another program, such as a
    virus scanner, reads the last version, so this tries a few times."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            return path.write_text(text, encoding="utf-8", newline="\n")
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(0.3)


def save_metrics(section, values):
    """Write one section of outputs/metrics.json, keeping the other sections.

    The report and slides read every number from this file, so they can never
    disagree with the code.
    """
    metrics = load_metrics() if config.METRICS_FILE.exists() else {}
    metrics[section] = _plain(values)
    write_text(config.METRICS_FILE, json.dumps(metrics, indent=2) + "\n")


def load_metrics():
    return json.loads(config.METRICS_FILE.read_text(encoding="utf-8"))


def save_table(frame, name, index=False):
    text = frame.to_csv(index=index, float_format="%.6g", lineterminator="\n")
    write_text(config.TABLE_DIR / f"{name}.csv", text)


def load_table(name):
    return pd.read_csv(config.TABLE_DIR / f"{name}.csv")


def load_processed(name):
    return pd.read_csv(config.PROCESSED_DIR / f"{name}.csv")


def margin_of_error(rate, loans):
    """How far an observed rate can land from `rate` by chance (95%)."""
    return 1.96 * np.sqrt(rate * (1 - rate) / loans)


def bootstrap_interval(data, statistic, draws=1000):
    """95% interval: recompute a statistic on loans resampled with replacement."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    values = [statistic(data.iloc[rng.integers(0, len(data), len(data))])
              for _ in range(draws)]
    return np.percentile(values, [2.5, 97.5])
