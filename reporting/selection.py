"""Recover the original method cohort from an augmented tables export."""

import json
from pathlib import Path

import pandas as pd


def select_tables(cfg, tables, include_ndt):
    def read(name):
        return pd.read_csv(
            tables / name,
            dtype={"scan": str},
            low_memory=False,
            float_precision="round_trip",
        )

    local = read("local_trials.csv")
    has_ndt = local.method.eq("ndt").any()
    if include_ndt and not has_ndt:
        raise ValueError("--include-ndt requires an input containing saved NDT trials")
    if include_ndt or not has_ndt:
        return cfg
    if "common_four" not in local:
        raise ValueError(
            "This input lacks the historical cohort. Supply the original four-method dataset."
        )
    for path in tables.glob("*.csv"):
        if path.stem in {
            "cohorts",
            "public_ndt",
            "ndt_sensitivity",
            "ndt_checks",
        } or path.stem.startswith("grid_"):
            path.unlink()  # Temporary output copy only
            continue
        frame = read(path.name)
        if "method" in frame and frame.method.eq("ndt").any():
            four = frame[frame.method != "ndt"].copy()
            if "common_four" in four:
                four["common"] = four.pop("common_four")
            four.to_csv(path, index=False)
    # The augmented Munich archive retains the historical common_four mask.
    if cfg.get("name") == "Munich · Five local methods":
        return json.loads(Path(__file__).with_name("munich.json").read_text())
    result = {k: v for k, v in cfg.items() if k not in ("cohort_note", "expected")}
    return result
