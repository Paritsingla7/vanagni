"""Does the ranking say anything about cells that are not already burning?

The headline evaluation scores every cell-day together, so a model can look
good by ranking the cells that burned yesterday at the top -- which a forest
officer already knows. This module re-scores the *same saved predictions*
(never re-fits) on subsets of cell-days defined by what was known on day d:

    all          every test cell-day (reproduces the headline numbers)
    continuing   the cell had a detection in the last 7 days (today included)
    quiet_cell   no detection in the cell in the last 7 days
    quiet_area   quiet_cell, and none in its neighbours either (a true new start)
    quiet_month  no detection in the cell in the last 30 days

Within each subset the cells are re-ranked per day, so precision@k is "the
top-k list you would hand out if already-burning cells were left off it".
Two reference rankings are added: `climatology` (the cell's burn rate in
earlier seasons times the time-of-season curve, both from training seasons
only) and the stages already saved by train.py.

Confidence intervals use the same 7-day block bootstrap as evaluate.py, with
one set of draws per season shared by every stage and subset (paired).

Writes <processed>/newfire.json.

    python -m wfpin.newfire [--config config/uttarakhand.yaml]
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from wfpin.config import cli_args, paths
from wfpin.evaluate import _ci, _load_predictions, precision_at_k_by_day
from wfpin.features import LABEL
from wfpin.train import _season_of

CLIMATOLOGY = "climatology"
KNOWN = ["fire_today", "fire_count_7d", "fire_count_30d", "neighbor_fire_pressure_7d"]

# name -> (mask over the known-on-day-d columns, plain description)
SUBSETS = {
    "all": (lambda f: np.ones(len(f), dtype=bool), "every test cell-day"),
    "continuing": (lambda f: f["fire_count_7d"].to_numpy() > 0,
                   "the cell had a detection in the last 7 days (today included)"),
    "quiet_cell": (lambda f: f["fire_count_7d"].to_numpy() == 0,
                   "no detection in the cell in the last 7 days"),
    "quiet_area": (lambda f: (f["fire_count_7d"].to_numpy() == 0)
                   & (f["neighbor_fire_pressure_7d"].to_numpy() == 0),
                   "no detection in the cell or its neighbours in the last 7 days"),
    "quiet_month": (lambda f: f["fire_count_30d"].to_numpy() == 0,
                    "no detection in the cell in the last 30 days"),
}

# (name, a, b): a minus b, paired. Skipped when a stage was not run.
COMPARISONS = [
    ("weather_lift", "3", "2"),
    ("fuel_terrain_lift", "4a", "3"),
    ("human_vs_fuel", "4b", "4a"),
    ("history_vs_climatology", "2", CLIMATOLOGY),
    ("full_model_vs_climatology", "4b", CLIMATOLOGY),
    ("full_model_vs_fwi", "4b", "fwi"),
]


# --- metrics ---------------------------------------------------------------------------


class RankedAP:
    """Average precision for one score vector under many row weightings.

    Sorting once and re-using the order makes a bootstrap draw a pair of
    cumulative sums. Equal to sklearn's average_precision_score with
    sample_weight (ties share one threshold), which is what a resample with
    replacement is: weight = how many times the row was drawn."""

    def __init__(self, y: np.ndarray, score: np.ndarray):
        order = np.argsort(-score, kind="stable")
        s = score[order]
        self.order = order
        self.y = y[order].astype(float)
        self.ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])  # last row of each tie group

    def __call__(self, weight: np.ndarray | None = None) -> float:
        w = np.ones(len(self.y)) if weight is None else weight[self.order].astype(float)
        hits, seen = np.cumsum(w * self.y)[self.ends], np.cumsum(w)[self.ends]
        if hits[-1] == 0:
            return float("nan")
        precision = np.divide(hits, seen, out=np.zeros_like(hits), where=seen > 0)
        return float(np.sum(np.diff(hits, prepend=0.0) * precision) / hits[-1])


def block_draws(dates: pd.Series, block_days: int, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """(block number of each row, n x n_blocks draw counts): the season cut
    into block_days-long blocks, drawn with replacement n times."""
    block = ((dates - dates.min()).dt.days // block_days).to_numpy()
    n_blocks = int(block.max()) + 1
    picks = rng.integers(0, n_blocks, size=(n, n_blocks))
    counts = np.stack([np.bincount(p, minlength=n_blocks) for p in picks])
    return block, counts


def climatology(panel: pd.DataFrame, season: int) -> pd.DataFrame:
    """(cell_id, date) -> score for `season`'s test rows, from earlier
    seasons only: the cell's in-season burn rate times the share of fire
    that falls at that point of the season (15-day smoothed)."""
    known = panel[panel["in_season"] & panel[LABEL].notna()]
    train, test = known[known["season"] < season], known[known["season"] == season]
    y = train[LABEL].astype(float)
    cell_rate = y.groupby(train["cell_id"]).mean()
    doy_rate = y.groupby(train["date"].dt.dayofyear).mean()
    # Circular smoothing, so a season that wraps the new year stays continuous.
    full = doy_rate.reindex(range(1, 367)).fillna(0.0).to_numpy()
    padded = np.r_[full[-7:], full, full[:7]]
    smooth = pd.Series(np.convolve(padded, np.ones(15) / 15, mode="valid"), index=range(1, 367))
    score = (test["cell_id"].map(cell_rate).fillna(0.0).to_numpy()
             * test["date"].dt.dayofyear.map(smooth).to_numpy())
    return pd.DataFrame({"cell_id": test["cell_id"].to_numpy(), "date": test["date"].to_numpy(),
                         LABEL: test[LABEL].astype(bool).to_numpy(), "score": score})


def load_known(path: Path) -> pd.DataFrame:
    """The panel columns this analysis needs: keys, label, season, and what
    was known about fire on day d. No weather or static features."""
    import pyarrow.parquet as pq
    available = set(pq.read_schema(path).names)
    season = ["season"] if "season" in available else []
    panel = pd.read_parquet(path, columns=["cell_id", "date", LABEL, "in_season", *season, *KNOWN])
    return panel.assign(season=_season_of(panel))


# --- one season ------------------------------------------------------------------------


def season_frame(panel: pd.DataFrame, season: int, stages: list[str], predictions_dir: Path,
                 tag: str = "") -> pd.DataFrame:
    """One row per test cell-day: the label, what was known on day d, and a
    score column per stage (plus climatology)."""
    test = panel[(panel["season"] == season) & panel["in_season"] & panel[LABEL].notna()]
    frame = test[["cell_id", "date", *KNOWN]].sort_values(["date", "cell_id"])
    frame = frame.reset_index(drop=True)
    sources = {s: _load_predictions(s, season, tag, predictions_dir) for s in stages}
    sources[CLIMATOLOGY] = climatology(panel, season)
    for name, pred in sources.items():
        pred = pred.sort_values(["date", "cell_id"]).reset_index(drop=True)
        if not pred[["cell_id", "date"]].equals(frame[["cell_id", "date"]]):
            raise ValueError(f"{name} season {season}: predictions do not cover the test rows")
        frame[f"score_{name}"] = pred["score"].to_numpy()
        frame[LABEL] = pred[LABEL].to_numpy(dtype=bool)
    return frame


def season_scores(frame: pd.DataFrame, names: list[str], k: int, n_boot: int, block_days: int,
                  rng, subsets: dict | None = None) -> dict:
    """{subset: {stage: metrics + bootstrap draws}} for one season."""
    block, counts = block_draws(frame["date"], block_days, n_boot, rng)
    out = {}
    for subset, (mask_of, _) in (subsets or SUBSETS).items():
        mask = mask_of(frame)
        part = frame[mask]
        y = part[LABEL].to_numpy(dtype=float)
        if y.sum() == 0:
            continue
        block_of_row = block[mask]
        day_index = pd.Index(sorted(part["date"].unique()))
        day_w = counts[:, ((day_index - frame["date"].min()).days // block_days)]
        out[subset] = {"_rows": int(mask.sum()),
                       "_share_of_fires": float(y.sum() / frame[LABEL].sum())}
        for name in names:
            ap = RankedAP(y, part[f"score_{name}"].to_numpy())
            daily = precision_at_k_by_day(
                part[["date", LABEL]].assign(score=part[f"score_{name}"]), k
            ).reindex(day_index).to_numpy()
            out[subset][name] = {
                "pr_auc": ap(),
                "precision_at_k": float(daily.mean()),
                "base_rate": float(y.mean()),
                "n_positive": int(y.sum()),
                "n_days": len(day_index),
                "_boot_pr_auc": np.array([ap(c[block_of_row]) for c in counts]),
                "_boot_precision_at_k": (day_w @ daily) / day_w.sum(axis=1),
            }
    return out


def list_makeup(frame: pd.DataFrame, stage: str, k: int) -> dict:
    """Of the full ranking's daily top-k: how many were already burning, and
    how many of its hits came from them."""
    top = (frame.sort_values(["date", f"score_{stage}"], ascending=[True, False])
           .groupby("date").head(k))
    cont = top["fire_count_7d"].to_numpy() > 0
    hit = top[LABEL].to_numpy(dtype=bool)
    days = top["date"].nunique()
    return {"listed_per_day": k, "listed_continuing": float(cont.sum() / days),
            "hits": float(hit.sum() / days), "hits_continuing": float((hit & cont).sum() / days),
            "hits_quiet": float((hit & ~cont).sum() / days)}


# --- assembling newfire.json -------------------------------------------------------------


def _mean_entry(rows: list[dict], draws: dict, k: int) -> dict:
    return {
        "pr_auc": float(np.mean([r["pr_auc"] for r in rows])),
        "pr_auc_ci": _ci(np.nanmean(draws["_boot_pr_auc"], axis=0)),
        "precision_at_k": float(np.mean([r["precision_at_k"] for r in rows])),
        "precision_at_k_ci": _ci(np.mean(draws["_boot_precision_at_k"], axis=0)),
        "hits_per_day": float(np.mean([r["precision_at_k"] for r in rows]) * k),
        "base_rate": float(np.mean([r["base_rate"] for r in rows])),
        "n_positive": int(sum(r["n_positive"] for r in rows)),
    }


def analyse(config: dict, panel: pd.DataFrame, predictions_dir: Path | None = None,
            seed: int = 0) -> dict:
    ev = config["evaluation"]
    k, n_boot = ev["precision_at_k"], ev["bootstrap_samples"]
    block_days = ev["bootstrap_block_days"]
    predictions_dir = predictions_dir or paths(config).predictions
    stages = list(config["ablation"]["stages"])
    names = [*stages, CLIMATOLOGY]
    rng = np.random.default_rng(seed)
    per_season, makeup = {}, {}
    for season in ev["test_seasons"]:
        frame = season_frame(panel, season, stages, predictions_dir)
        per_season[season] = season_scores(frame, names, k, n_boot, block_days, rng)
        makeup[season] = list_makeup(frame, "4b" if "4b" in stages else stages[-1], k)
        print(f"[season {season}] {len(frame):,} test rows scored", flush=True)

    subsets = {}
    for subset, (_, text) in SUBSETS.items():
        seasons = [s for s in per_season if subset in per_season[s]]
        if not seasons:
            continue
        entries, boots = [], {}
        for name in names:
            rows = [{"season": s, **{m: v for m, v in per_season[s][subset][name].items()
                                     if not m.startswith("_")}} for s in seasons]
            boots[name] = {key: np.array([per_season[s][subset][name][key] for s in seasons])
                           for key in ("_boot_pr_auc", "_boot_precision_at_k")}
            entries.append({"stage": name, "per_season": rows,
                            "mean": _mean_entry(rows, boots[name], k)})
        comparisons = []
        for cname, a, b in COMPARISONS:
            if a not in names or b not in names:
                continue
            entry = {"name": cname, "a": a, "b": b}
            for metric in ("pr_auc", "precision_at_k"):
                point = [per_season[s][subset][a][metric] - per_season[s][subset][b][metric]
                         for s in seasons]
                key = f"_boot_{metric}"
                ci = _ci(np.nanmean(boots[a][key] - boots[b][key], axis=0))
                entry[f"delta_{metric}"] = float(np.mean(point))
                entry[f"delta_{metric}_ci"] = ci
                entry[f"delta_{metric}_per_season"] = dict(
                    zip(map(str, seasons), point, strict=True))
                entry[f"{metric}_verdict"] = ("no detectable difference" if ci[0] <= 0 <= ci[1]
                                              else ("a better" if ci[0] > 0 else "b better"))
            comparisons.append(entry)
        subsets[subset] = {
            "definition": text,
            "share_of_rows": float(np.mean([per_season[s][subset]["_rows"]
                                            / per_season[s]["all"]["_rows"] for s in seasons])),
            "share_of_fires": float(np.mean([per_season[s][subset]["_share_of_fires"]
                                             for s in seasons])),
            "stages": entries,
            "comparisons": comparisons,
        }
    return {
        "generated_at": date.today().isoformat(),
        "k": k,
        "test_seasons": ev["test_seasons"],
        "bootstrap": {"samples": n_boot, "block_days": block_days},
        "list_makeup": {"per_season": {str(s): m for s, m in makeup.items()},
                        "mean": {key: float(np.mean([m[key] for m in makeup.values()]))
                                 for key in next(iter(makeup.values()))}},
        "subsets": subsets,
    }


# --- would a model trained only on quiet cells do better? -------------------------------

QUIET_TAG = "_quiet"
QUIET_STAGES = ["2", "3", "4a", "4b"]


def train_quiet(config: dict, force: bool = False) -> None:
    """Fit the learned stages on quiet cell-days only (no detection in the
    cell in the last 7 days), with the same folds and settings. Artifacts get
    the `_quiet` tag, so the headline models are untouched."""
    from wfpin.train import load_panel, run
    panel = load_panel(paths(config).processed / "panel.parquet")
    quiet = panel[panel["fire_count_7d"] == 0]
    stages = [s for s in QUIET_STAGES if s in config["ablation"]["stages"]]
    run(config, quiet, stages, QUIET_TAG, force=force)


def compare_quiet(config: dict, panel: pd.DataFrame, predictions_dir: Path | None = None,
                  seed: int = 0) -> dict:
    """On quiet cell-days: each stage trained on everything against the same
    stage trained on quiet cell-days only (paired bootstrap)."""
    ev = config["evaluation"]
    k, n_boot = ev["precision_at_k"], ev["bootstrap_samples"]
    block_days = ev["bootstrap_block_days"]
    predictions_dir = predictions_dir or paths(config).predictions
    stages = [s for s in QUIET_STAGES if s in config["ablation"]["stages"]]
    names = [*stages, *(f"{s}{QUIET_TAG}" for s in stages)]
    rng = np.random.default_rng(seed)
    only = {"quiet_cell": (lambda f: np.ones(len(f), dtype=bool), SUBSETS["quiet_cell"][1])}
    per_season = {}
    for season in ev["test_seasons"]:
        frame = season_frame(panel, season, stages, predictions_dir)
        frame = frame[SUBSETS["quiet_cell"][0](frame)].reset_index(drop=True)
        for stage in stages:
            pred = _load_predictions(stage, season, QUIET_TAG, predictions_dir)
            pred = pred.sort_values(["date", "cell_id"]).reset_index(drop=True)
            if not pred[["cell_id", "date"]].equals(frame[["cell_id", "date"]]):
                raise ValueError(f"stage {stage}{QUIET_TAG} season {season}: rows differ")
            frame[f"score_{stage}{QUIET_TAG}"] = pred["score"].to_numpy()
        per_season[season] = season_scores(frame, names, k, n_boot, block_days, rng,
                                           only)["quiet_cell"]
        print(f"[quiet season {season}] {len(frame):,} rows scored", flush=True)
    seasons = list(per_season)
    out = {"definition": "trained and tested on quiet cell-days only", "k": k, "stages": [],
           "comparisons": []}
    boots = {}
    for name in names:
        rows = [{"season": s, **{m: v for m, v in per_season[s][name].items()
                                 if not m.startswith("_")}} for s in seasons]
        boots[name] = {key: np.array([per_season[s][name][key] for s in seasons])
                       for key in ("_boot_pr_auc", "_boot_precision_at_k")}
        out["stages"].append({"stage": name, "mean": _mean_entry(rows, boots[name], k)})
    pairs = [(f"quiet_training_{s}", f"{s}{QUIET_TAG}", s) for s in stages]
    pairs += [(f"{n}{QUIET_TAG}", f"{a}{QUIET_TAG}", f"{b}{QUIET_TAG}")
              for n, a, b in COMPARISONS if a in stages and b in stages]
    for cname, a, b in pairs:
        entry = {"name": cname, "a": a, "b": b}
        for metric in ("pr_auc", "precision_at_k"):
            key = f"_boot_{metric}"
            point = [per_season[s][a][metric] - per_season[s][b][metric] for s in seasons]
            ci = _ci(np.nanmean(boots[a][key] - boots[b][key], axis=0))
            entry[f"delta_{metric}"] = float(np.mean(point))
            entry[f"delta_{metric}_ci"] = ci
            entry[f"{metric}_verdict"] = ("no detectable difference" if ci[0] <= 0 <= ci[1]
                                          else ("a better" if ci[0] > 0 else "b better"))
        out["comparisons"].append(entry)
    return out


def _add_args(parser) -> None:
    parser.add_argument("--quiet-model", action="store_true",
                        help="also fit the stages on quiet cell-days only and compare")
    parser.add_argument("--only-quiet-model", action="store_true",
                        help="skip the re-scoring; add the quiet-model comparison to newfire.json")


if __name__ == "__main__":
    cfg, args = cli_args("Re-score the saved predictions on cells that are not already burning",
                         _add_args)
    out = paths(cfg).processed / "newfire.json"
    panel = load_known(paths(cfg).processed / "panel.parquet")
    result = json.loads(out.read_text()) if args.only_quiet_model else analyse(cfg, panel)
    if args.quiet_model or args.only_quiet_model:
        train_quiet(cfg)
        result["quiet_model"] = compare_quiet(cfg, panel)
    out.write_text(json.dumps(result, indent=2))
    print(f"wrote {out}")
