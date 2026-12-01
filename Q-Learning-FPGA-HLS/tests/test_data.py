import numpy as np
import pandas as pd

from src.data import clean, parse_design_id, prepare


def test_parse_design_id():
    benchmark, knobs = parse_design_id("2mm.__PARA__L0-1.__PARA__L1-2.__PIPE__L0-off.__TILE__L2-8")
    assert benchmark == "2mm"
    assert knobs == {
        ("PARA", 0): "1",
        ("PARA", 1): "2",
        ("PIPE", 0): "off",
        ("TILE", 2): "8",
    }


def test_clean_removes_failures():
    frame = pd.DataFrame(
        {
            "design_id": [
                "bench.__PARA__L0-1",
                "bench.__PARA__L0-2",
                "bench.__PARA__L0-4",
                "bench.__PARA__L0-8",
            ],
            "latency_average_cycles": [0, 100, 100, 5000],
            "resources_lut_used": [10, 20, 30, 40],
        }
    )
    cleaned = clean(frame, max_latency_factor=3)
    assert cleaned["design_id"].tolist() == ["bench.__PARA__L0-2", "bench.__PARA__L0-4"]


def test_prepare_produces_transferable_state():
    prepared = prepare("data/raw/hlsyn_design_space_plot_data.csv", seed=1)
    assert prepared.train_benchmarks and prepared.test_benchmarks
    assert set(prepared.train_benchmarks).isdisjoint(prepared.test_benchmarks)
    assert all(isinstance(row["state"], tuple) for row in prepared.frame.to_dict("records"))
    assert all(len(row["state"]) == 5 for row in prepared.frame.to_dict("records"))
    assert np.isfinite(prepared.budgets["resources_lut_used"])
