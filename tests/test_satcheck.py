"""The satellite check labels a prediction row by the *next* day's fire."""
import pandas as pd

from wfpin.satcheck import _next_day_label


def test_next_day_label_reads_the_following_day_only():
    pred = pd.DataFrame({"cell_id": [1, 1, 2],
                         "date": pd.to_datetime(["2024-04-01", "2024-04-02", "2024-04-01"])})
    days = pd.DataFrame({"cell_id": [1, 2], "date": pd.to_datetime(["2024-04-02", "2024-04-01"])})
    # Cell 1 burned on Apr 2 -> the Apr 1 row is positive; cell 2's same-day fire is not.
    assert list(_next_day_label(pred, days)) == [True, False, False]
