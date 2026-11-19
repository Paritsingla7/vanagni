"""A side run: the label built from both VIIRS satellites (Suomi-NPP or NOAA-20).

Suomi-NPP alone records about two-thirds of the fire cell-days the two see
between them (wfpin.satcheck), and it is the older satellite. This runs the
whole pipeline once more with `label.satellites = [N, N20]` and leaves every
headline artifact alone: the panel is panel_both.parquet, and models and
predictions carry the `_both` tag.

NOAA-20's archive starts in April 2018, so training uses seasons from
`--min-season` (default 2019) on; earlier rows would mix a one-satellite
label into a two-satellite one. History features are rebuilt from both
satellites too.

It answers three questions, written to <processed>/labelcheck.json:

1. With the fuller label, does the hypothesis result change? (`evaluation`)
2. Does the ranking find more fires, on all cells and on quiet ones? (`newfire`)
3. Against the two-satellite label, does a model trained on it beat the
   headline one-satellite model? (`vs_headline`, paired bootstrap)

    python -m wfpin.labelcheck [--config config/uttarakhand.yaml] [--min-season 2019]
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np

from wfpin.config import cli_args, paths
from wfpin.evaluate import _ci, _load_predictions, evaluate, season_scores
from wfpin.features import LABEL
from wfpin.newfire import analyse, load_known

TAG = "_both"
SATELLITES = ["N", "N20"]
STAGES = ["1", "fwi", "2", "3", "4a", "4b"]
PANEL = "panel_both.parquet"


def both_config(config: dict) -> dict:
    return {**config, "label": {**config["label"], "satellites": SATELLITES}}


def build(config: dict) -> None:
    from wfpin.panel import build_panel_from_files
    out = paths(config).processed / PANEL
    if out.exists():
        print(f"{out} exists, keeping it", flush=True)
        return
    build_panel_from_files(both_config(config), out_path=out)


def train(config: dict, min_season: int, panel_name: str = PANEL, tag: str = TAG) -> None:
    from wfpin.train import _season_of, load_panel, run
    panel = load_panel(paths(config).processed / panel_name)
    panel = panel[_season_of(panel) >= min_season]
    stages = [s for s in STAGES if s in config["ablation"]["stages"]]
    run(config, panel, stages, tag)


def control_tag(min_season: int) -> str:
    return f"_n{min_season}"


def paired(config: dict, a: dict, b: dict, seed: int = 0) -> dict:
    """a minus b, full model, on the same rows and the same label: per season and the mean
    with a paired block-bootstrap CI. `a` / `b` map season -> prediction frame."""
    ev = config["evaluation"]
    k = ev["precision_at_k"]
    rng = np.random.default_rng(seed)
    per = {s: season_scores({"a": a[s], "b": b[s]}, k, ev["bootstrap_samples"],
                            ev["bootstrap_block_days"], rng) for s in a}
    out = {"per_season": {str(s): {"a": v["a"]["pr_auc"], "b": v["b"]["pr_auc"]}
                          for s, v in per.items()}}
    for metric in ("pr_auc", "precision_at_k"):
        key = f"_boot_{metric}"
        out[metric] = {
            "a": float(np.mean([v["a"][metric] for v in per.values()])),
            "b": float(np.mean([v["b"][metric] for v in per.values()])),
            "delta_ci": _ci(np.mean([v["a"][key] - v["b"][key] for v in per.values()], axis=0)),
        }
        out[metric]["delta"] = out[metric]["a"] - out[metric]["b"]
    return out


def control(config: dict, min_season: int) -> dict:
    """Separates the two changes in this run. The headline label, trained from the same
    season: (1) control vs headline on the headline label = the cost of the shorter
    window; (2) two-satellite model vs control on the two-satellite label = the label's
    own effect, with the window held fixed."""
    tag = control_tag(min_season)
    train(config, min_season, "panel.parquet", tag)
    pred_dir = paths(config).predictions
    seasons = config["evaluation"]["test_seasons"]
    load = {t: {s: _load_predictions("4b", s, t, pred_dir) for s in seasons}
            for t in ("", tag, TAG)}
    on_both_label = {s: load[tag][s].drop(columns=LABEL).merge(
        load[TAG][s][["cell_id", "date", LABEL]], on=["cell_id", "date"]) for s in seasons}
    return {
        "tag": tag,
        "window_cost": paired(config, load[tag], load[""]),
        "label_effect": paired(config, load[TAG], on_both_label),
    }


def vs_headline(config: dict, seed: int = 0) -> dict:
    """Both models scored against the two-satellite label on the same rows: the
    headline model's predictions keep their scores and take the new label."""
    ev = config["evaluation"]
    pred_dir = paths(config).predictions
    rng = np.random.default_rng(seed)
    per_season = {}
    for season in ev["test_seasons"]:
        both = _load_predictions("4b", season, TAG, pred_dir)
        head = _load_predictions("4b", season, "", pred_dir)
        head = head.drop(columns=LABEL).merge(both[["cell_id", "date", LABEL]],
                                              on=["cell_id", "date"], how="inner")
        if len(head) != len(both):
            raise ValueError(f"season {season}: the two runs cover different test rows")
        per_season[season] = season_scores({"both": both, "headline": head}, ev["precision_at_k"],
                                           ev["bootstrap_samples"], ev["bootstrap_block_days"], rng)
    k = ev["precision_at_k"]
    out = {}
    for metric in ("pr_auc", "precision_at_k"):
        key = f"_boot_{metric}"
        draws = np.mean([per_season[s]["both"][key] - per_season[s]["headline"][key]
                         for s in per_season], axis=0)
        out[metric] = {
            "both": float(np.mean([per_season[s]["both"][metric] for s in per_season])),
            "headline": float(np.mean([per_season[s]["headline"][metric] for s in per_season])),
            "delta": float(np.mean([per_season[s]["both"][metric]
                                    - per_season[s]["headline"][metric] for s in per_season])),
            "delta_ci": _ci(draws),
        }
    out["hits_per_day"] = {key: v * k for key, v in out["precision_at_k"].items()
                           if key != "delta_ci"}
    out["hits_per_day"]["delta_ci"] = [v * k for v in out["precision_at_k"]["delta_ci"]]
    return out


def check(config: dict, min_season: int) -> dict:
    build(config)
    train(config, min_season)
    stages = [s for s in STAGES if s in config["ablation"]["stages"]]
    panel = load_known(paths(config).processed / PANEL)
    panel = panel[panel["season"] >= min_season]   # the burn-rate map, too, sees only these
    manifest = json.loads((paths(config).processed / "panel_both_manifest.json").read_text())
    return {
        "generated_at": date.today().isoformat(),
        "satellites": SATELLITES,
        "train_from_season": min_season,
        "label_filter_steps": manifest["detection_filter_steps"],
        "in_season_base_rate": manifest["in_season_base_rate"],
        "evaluation": evaluate(both_config(config), stages=stages, tag=TAG),
        "newfire": analyse(config, panel, tag=TAG, stages=stages),
        "vs_headline": vs_headline(config),
        "control": control(config, min_season),
    }


def _add_args(parser) -> None:
    parser.add_argument("--min-season", type=int, default=2019,
                        help="first season used for training (NOAA-20 starts April 2018)")
    parser.add_argument("--only-control", action="store_true",
                        help="add the same-window control to an existing labelcheck.json")


if __name__ == "__main__":
    cfg, args = cli_args("Side run: the label from both VIIRS satellites", _add_args)
    out = paths(cfg).processed / "labelcheck.json"

    def public(x):
        if isinstance(x, dict):
            return {k: public(v) for k, v in x.items() if not str(k).startswith("_")}
        if isinstance(x, list):
            return [public(v) for v in x]
        return x

    if args.only_control:
        result = json.loads(out.read_text())
        result["control"] = control(cfg, args.min_season)
    else:
        result = check(cfg, args.min_season)
    out.write_text(json.dumps(public(result), indent=2, default=float))
    print(f"wrote {out}")
