import math

import pandas as pd

from src.metrics.report import gap_closed


def _df():
    rows = [
        {"line": "raw_v", "seed": 0, "generation": 0, "gpu": "T4", "val_ppl": 5.0, "rare_recall": 0.3},
        {"line": "raw_v", "seed": 0, "generation": 1, "gpu": "L4", "val_ppl": 6.0, "rare_recall": 0.1},
        {"line": "filt", "seed": 0, "generation": 1, "gpu": "L4", "val_ppl": 5.5, "rare_recall": 0.2},
        {"line": "old", "seed": 0, "generation": 1, "gpu": "T4", "val_ppl": 5.5, "rare_recall": 0.2},
    ]
    return pd.DataFrame(rows)


def test_gap_closed_same_sign_for_both_directions():
    g = gap_closed(_df(), "raw_v", {"val_ppl": False, "rare_recall": True}).set_index("line")
    assert math.isclose(g.loc["filt", "val_ppl_gap_closed"], 0.5)
    assert math.isclose(g.loc["filt", "rare_recall_gap_closed"], 0.5)


def test_gap_closed_skips_other_gpu():
    g = gap_closed(_df(), "raw_v", {"val_ppl": False}).set_index("line")
    assert math.isnan(g.loc["old", "val_ppl_gap_closed"])
