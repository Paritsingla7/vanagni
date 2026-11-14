"""Could another VIIRS satellite stand in for Suomi-NPP?

The label is Suomi-NPP only (config `label.satellites`). A live system
depends on whichever satellite still delivers near-real-time data, so this
asks two things of the detections already downloaded:

1. Do the satellites agree on which cell-days burned (same filters, same grid)?
2. Do the saved full-model predictions -- trained and fed on Suomi-NPP --
   rank the other satellite's next-day fires as well as Suomi-NPP's?

Nothing is re-fitted. Writes <processed>/satellites.json.

    python -m wfpin.satcheck [--config config/uttarakhand.yaml] [--other N20]
"""
from __future__ import annotations

import json
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from wfpin.config import cli_args, paths
from wfpin.evaluate import RISK_STAGE, _load_predictions, precision_at_k_by_day
from wfpin.features import LABEL
from wfpin.panel import fire_days, qualify_detections, scored_cells


def qualified_fire_days(config: dict, satellite: str, fires: pd.DataFrame, static: pd.DataFrame,
                        state: gpd.GeoDataFrame) -> pd.DataFrame:
    """(cell_id, date) fire days for one satellite, through the label's own filters."""
    cfg = {**config, "label": {**config["label"], "satellites": [satellite]}}
    landcover = paths(config).processed / "landcover.tif"
    det, _ = qualify_detections(fires, static, state, landcover, cfg)
    return fire_days(det)[["cell_id", "date"]]


def _next_day_label(pred: pd.DataFrame, days: pd.DataFrame) -> np.ndarray:
    """For each prediction row (cell, day d): did `days` hold a fire on d+1?"""
    key = pd.MultiIndex.from_frame(days)
    rows = pd.MultiIndex.from_arrays([pred["cell_id"], pred["date"] + pd.Timedelta(days=1)])
    return rows.isin(key)


def check(config: dict, other: str = "N20") -> dict:
    p, k = paths(config), config["evaluation"]["precision_at_k"]
    own = config["label"]["satellites"][0]
    static = pd.read_parquet(p.processed / "static_layers.parquet")
    fires = pd.read_csv(p.raw / "fire/firms_viirs.csv")
    state = gpd.read_file(p.raw / "osm/osm_state.gpkg")
    days = {s: qualified_fire_days(config, s, fires, static, state) for s in (own, other)}
    scored = set(scored_cells(static, config)["cell_id"])
    seasons = []
    for season in config["evaluation"]["test_seasons"]:
        pred = _load_predictions(RISK_STAGE, season, "", p.predictions)
        pred = pred[pred["cell_id"].isin(scored)].reset_index(drop=True)
        y = {s: _next_day_label(pred, d) for s, d in days.items()}
        if not np.array_equal(y[own], pred[LABEL].to_numpy(dtype=bool)):
            raise ValueError(f"season {season}: rebuilt {own} label differs from the saved one")
        y["either"] = y[own] | y[other]
        both = int((y[own] & y[other]).sum())
        entry = {"season": season, "fire_cell_days": {s: int(v.sum()) for s, v in y.items()},
                 "seen_by_both": both,
                 f"share_of_{own}_also_{other}": both / max(int(y[own].sum()), 1),
                 f"share_of_{other}_also_{own}": both / max(int(y[other].sum()), 1),
                 "scores": {}}
        for s, v in y.items():
            frame = pred[["date", "score"]].assign(**{LABEL: v})
            entry["scores"][s] = {
                "pr_auc": float(average_precision_score(v, pred["score"])),
                "hits_per_day": float(precision_at_k_by_day(frame, k).mean() * k),
                "base_rate": float(v.mean())}
        seasons.append(entry)
        print(f"[season {season}] {entry['fire_cell_days']}", flush=True)

    def mean(path):
        vals = []
        for e in seasons:
            for part in path:
                e = e[part]
            vals.append(e)
        return float(np.mean(vals))

    return {
        "generated_at": date.today().isoformat(), "k": k, "label_satellite": own, "other": other,
        "stage": RISK_STAGE, "per_season": seasons,
        "mean": {f"share_of_{own}_also_{other}": mean([f"share_of_{own}_also_{other}"]),
                 f"share_of_{other}_also_{own}": mean([f"share_of_{other}_also_{own}"]),
                 "scores": {s: {m: mean(["scores", s, m])
                                for m in ("pr_auc", "hits_per_day", "base_rate")}
                            for s in (own, other, "either")}},
    }


def _add_args(parser) -> None:
    parser.add_argument("--other", default="N20", help="FIRMS satellite code to compare with")


if __name__ == "__main__":
    cfg, args = cli_args("Compare the label satellite with another one", _add_args)
    out = paths(cfg).processed / "satellites.json"
    out.write_text(json.dumps(check(cfg, args.other), indent=2))
    print(f"wrote {out}")
