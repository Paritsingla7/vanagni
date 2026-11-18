"""The new-fire analysis: weighted AP equals a resample, subsets use only what
was known on day d, and the climatology baseline never sees the test season."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from wfpin.evaluate import RankedAP
from wfpin.features import LABEL
from wfpin.newfire import SUBSETS, block_draws, climatology, list_makeup


def test_ranked_ap_matches_sklearn_with_ties_and_on_a_resample():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.1
    score = np.round(rng.random(500), 1)            # heavy ties
    ap = RankedAP(y.astype(float), score)
    assert np.isclose(ap(), average_precision_score(y, score))
    # A resample with replacement == weighting each row by its draw count.
    rows = rng.integers(0, 500, 500)
    weight = np.bincount(rows, minlength=500)
    assert np.isclose(ap(weight), average_precision_score(y[rows], score[rows]))


def test_ranked_ap_is_nan_when_a_draw_has_no_fires():
    ap = RankedAP(np.array([1.0, 0.0]), np.array([0.9, 0.1]))
    assert np.isnan(ap(np.array([0, 2])))


def test_block_draws_keep_whole_blocks_together():
    dates = pd.Series(pd.date_range("2024-03-01", periods=21).repeat(2))
    block, counts = block_draws(dates, 7, 50, np.random.default_rng(1))
    assert list(np.unique(block)) == [0, 1, 2] and counts.shape == (50, 3)
    assert (counts.sum(axis=1) == 3).all()          # as many blocks drawn as there are


def test_subsets_split_on_what_was_known_that_day():
    f = pd.DataFrame({"fire_today": [True, False, False, False],
                      "fire_count_7d": [1, 2, 0, 0], "fire_count_30d": [1, 2, 3, 0],
                      "neighbor_fire_pressure_7d": [0, 0, 4, 0]})
    mask = {name: list(fn(f)) for name, (fn, _) in SUBSETS.items()}
    assert mask["continuing"] == [True, True, False, False]
    assert mask["quiet_cell"] == [False, False, True, True]
    assert mask["quiet_area"] == [False, False, False, True]
    assert mask["quiet_month"] == [False, False, False, True]
    # continuing and quiet_cell partition the rows.
    assert all(a != b for a, b in zip(mask["continuing"], mask["quiet_cell"], strict=True))


def _panel():
    days = pd.date_range("2022-03-01", periods=10).append(pd.date_range("2023-03-01", periods=10))
    rows = [{"cell_id": c, "date": d, "season": d.year, "in_season": True,
             LABEL: float(c == 1 and d.year == 2022)} for c in (1, 2) for d in days]
    return pd.DataFrame(rows)


def test_climatology_uses_earlier_seasons_only():
    panel = _panel()
    base = climatology(panel, 2023)
    # Cell 1 burned all of 2022, cell 2 never: cell 1 ranks first in 2023.
    by_cell = base.groupby("cell_id")["score"].mean()
    assert by_cell[1] > by_cell[2] == 0
    # Changing the test season's own labels changes nothing.
    flipped = panel.assign(**{LABEL: np.where(panel["season"] == 2023, 1.0, panel[LABEL])})
    assert np.allclose(climatology(flipped, 2023)["score"], base["score"])


def test_list_makeup_counts_hits_from_already_burning_cells():
    frame = pd.DataFrame({
        "date": pd.Timestamp("2024-04-01"), "cell_id": range(4),
        "score_4b": [0.9, 0.8, 0.7, 0.1], "fire_count_7d": [1, 0, 0, 0],
        LABEL: [True, True, False, True]})
    m = list_makeup(frame, "4b", k=2)
    assert m == {"listed_per_day": 2, "listed_continuing": 1.0, "hits": 2.0,
                 "hits_continuing": 1.0, "hits_quiet": 1.0}


def test_labelcheck_only_changes_the_satellites():
    from wfpin.config import load_config
    from wfpin.labelcheck import SATELLITES, both_config
    cfg = load_config()
    both = both_config(cfg)
    assert both["label"]["satellites"] == SATELLITES
    assert cfg["label"]["satellites"] == ["N"]            # the headline config is untouched
    assert {k: v for k, v in both["label"].items() if k != "satellites"} == \
           {k: v for k, v in cfg["label"].items() if k != "satellites"}
