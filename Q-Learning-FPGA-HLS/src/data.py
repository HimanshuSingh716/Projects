"""Load and prepare the HLSDataset design-space table for RL experiments.

Primary source: ``hlsyn_design_space_plot_data.csv`` from the public
`UT-LCA/ML4Accel-Dataset <https://github.com/UT-LCA/ML4Accel-Dataset>`_
repository.  Each ``design_id`` encodes the HLS knobs, e.g.::

    2mm.__PARA__L0-1.__PARA__L1-2.__PIPE__L0-off.__TILE__L2-8

so we can represent a configuration as a real knob vector instead of an
opaque row index.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_METRICS = [
    "latency_average_cycles",
    "resources_lut_used",
    "resources_ff_used",
    "resources_bram_used",
    "resources_dsp_used",
]
RESOURCE_METRICS = RAW_METRICS[1:]
Z_COLUMNS = ["z_" + name for name in RAW_METRICS]
STATE_COLUMNS = ["b_" + name for name in RAW_METRICS]
TOKEN_RE = re.compile(r"^(PARA|PIPE|TILE)__L(\d+)-(.+)$")

PIPE_TO_NUMBER = {"NA": 0, "off": 0, "flatten": 1, "pipeline": 2, "on": 2}


@dataclass
class PreparedData:
    """Everything the environment / trainer needs, derived from the raw CSV."""

    frame: pd.DataFrame
    knob_keys: list[tuple[str, int]]
    by_benchmark: dict[str, list[dict[str, Any]]]
    train_benchmarks: list[str]
    test_benchmarks: list[str]
    budgets: dict[str, float]
    scaler_mean: dict[str, float]
    scaler_std: dict[str, float]
    bin_edges: dict[str, np.ndarray]


def parse_design_id(design_id: str) -> tuple[str, dict[tuple[str, int], str]]:
    """Split a design ID into ``(benchmark, {(KIND, loop_index): value})``."""

    parts = design_id.split(".__")
    benchmark = parts[0]
    knobs: dict[tuple[str, int], str] = {}
    for token in parts[1:]:
        match = TOKEN_RE.match(token)
        if match is None:
            continue
        kind, loop, value = match.groups()
        knobs[(kind, int(loop))] = value
    return benchmark, knobs


def _knob_number(kind: str, value: str) -> float:
    if kind == "PIPE":
        return float(PIPE_TO_NUMBER.get(value, 0))
    try:
        return float(value)
    except ValueError:
        return -1.0


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV and attach the parsed benchmark/knob metadata."""

    frame = pd.read_csv(path)
    required = {"design_id", *RAW_METRICS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")

    parsed = frame["design_id"].map(parse_design_id)
    frame["benchmark"] = [benchmark for benchmark, _ in parsed]
    frame["knobs"] = [knobs for _, knobs in parsed]
    return frame


def clean(frame: pd.DataFrame, max_latency_factor: float = 10.0) -> pd.DataFrame:
    """Drop unusable rows and per-benchmark timing outliers.

    Zero latency / zero LUT designs are measurement failures in this table.
    A design whose latency is more than ``max_latency_factor`` times its
    benchmark median is treated as an failed synthesis run rather than a
    genuine point in the design space.
    """

    out = frame[frame["latency_average_cycles"] > 0].copy()
    out = out[out["resources_lut_used"] > 0].copy()
    if "benchmark" not in out.columns:
        out["benchmark"] = out["design_id"].map(lambda value: parse_design_id(value)[0])
    median_latency = out.groupby("benchmark")["latency_average_cycles"].transform("median")
    out = out[out["latency_average_cycles"] <= max_latency_factor * median_latency]
    return out.reset_index(drop=True)


def _build_knob_keys(frame: pd.DataFrame) -> list[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for knobs in frame["knobs"]:
        keys.update(knobs)
    return sorted(keys, key=lambda item: (item[0], item[1]))


def _knob_vector(knobs: dict[tuple[str, int], str], keys: list[tuple[str, int]]) -> tuple[float, ...]:
    """Fixed-length numeric knob vector; -1 means 'knob unavailable'."""

    return tuple(_knob_number(kind, knobs.get((kind, loop), "-1")) for kind, loop in keys)


def _split_benchmarks(benchmarks: list[str], test_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    shuffled = np.array(sorted(benchmarks))
    rng.shuffle(shuffled)
    n_test = max(1, round(len(shuffled) * test_fraction))
    n_test = min(n_test, len(shuffled) - 1)
    test = sorted(shuffled[:n_test].tolist())
    train = sorted(shuffled[n_test:].tolist())
    return train, test


def prepare(
    path: str | Path,
    test_fraction: float = 0.3,
    max_latency_factor: float = 10.0,
    n_buckets: int = 4,
    budget_quantile: float = 0.9,
    seed: int = 42,
) -> PreparedData:
    """Run the full data pipeline: load, clean, split, normalise, discretise."""

    frame = clean(load_raw(path), max_latency_factor=max_latency_factor)
    if frame.empty:
        raise ValueError("No usable designs left after cleaning.")
    knob_keys = _build_knob_keys(frame)
    train_benchmarks, test_benchmarks = _split_benchmarks(
        frame["benchmark"].unique().tolist(), test_fraction, seed
    )

    # Log-transform: resource and latency spans are several orders of magnitude.
    for column in RAW_METRICS:
        frame["log_" + column] = np.log1p(frame[column].astype(float))

    train_mask = frame["benchmark"].isin(train_benchmarks)
    scaler_mean: dict[str, float] = {}
    scaler_std: dict[str, float] = {}
    for column in RAW_METRICS:
        log_column = "log_" + column
        mean = float(frame.loc[train_mask, log_column].mean())
        std = float(frame.loc[train_mask, log_column].std(ddof=0)) or 1.0
        scaler_mean[column] = mean
        scaler_std[column] = std
        frame["z_" + column] = ((frame[log_column] - mean) / std).clip(-3.0, 3.0)

    # State = coarse bucket of each normalised metric.  Quantile edges come
    # ONLY from training benchmarks so held-out benchmarks do not leak.
    bin_edges: dict[str, np.ndarray] = {}
    quantiles = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
    for column in RAW_METRICS:
        z_column = "z_" + column
        edges = np.unique(np.quantile(frame.loc[train_mask, z_column], quantiles))
        bin_edges[column] = edges
        frame["b_" + column] = np.searchsorted(edges, frame[z_column], side="right")

    budgets = {
        column: float(frame.loc[train_mask, column].quantile(budget_quantile))
        for column in RESOURCE_METRICS
    }

    frame["knob_vector"] = [_knob_vector(k, knob_keys) for k in frame["knobs"]]
    frame["state"] = [tuple(int(v) for v in row) for row in frame[STATE_COLUMNS].to_numpy()]

    by_benchmark: dict[str, list[dict[str, Any]]] = {}
    for benchmark, group in frame.groupby("benchmark", sort=True):
        by_benchmark[benchmark] = group.to_dict("records")

    return PreparedData(
        frame=frame,
        knob_keys=knob_keys,
        by_benchmark=by_benchmark,
        train_benchmarks=train_benchmarks,
        test_benchmarks=test_benchmarks,
        budgets=budgets,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        bin_edges=bin_edges,
    )
