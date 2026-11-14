"""Phase 5: API contract (API_CONTRACT.md) against synthetic artifacts."""
import json

import pytest

from wfpin.serve.api import create_app


@pytest.fixture
def data_dir(tmp_path):
    risk = tmp_path / "risk"
    risk.mkdir()
    ring = [[79.0, 30.0], [79.05, 30.0], [79.05, 30.05], [79.0, 30.05], [79.0, 30.0]]
    (risk / "grid.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"cell_id": 7},
         "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    (risk / "index.json").write_text(json.dumps(
        {"stage": "4b", "ranges": [{"season": 2024, "start": "2024-02-15", "end": "2024-06-15"}]}))
    (risk / "2024-04-12.json").write_text(json.dumps(
        {"date": "2024-04-12", "stage": "4b", "season": 2024, "cells": {"7": [0.34, False]}}))
    (tmp_path / "ablation.json").write_text(json.dumps({"stages": []}))
    return tmp_path


def test_risk_ok(data_dir):
    r = create_app(data_dir).test_client().get("/api/risk?date=2024-04-12")
    body = r.get_json()
    assert r.status_code == 200 and body["date"] == "2024-04-12"
    props = body["features"][0]["properties"]
    assert props == {"cell_id": 7, "risk": 0.34, "fire_next_day": False}
    assert body["features"][0]["geometry"]["type"] == "Polygon"


@pytest.mark.parametrize("query, status, code", [
    ("date=2025-01-01", 400, "date_out_of_range"),
    ("date=nope", 400, "bad_date"),
    ("", 400, "bad_date"),
    ("date=2024-04-13", 404, "risk_not_built"),  # in range, file missing
])
def test_risk_errors(data_dir, query, status, code):
    r = create_app(data_dir).test_client().get(f"/api/risk?{query}")
    assert r.status_code == status and r.get_json()["error"] == code


def test_passthrough_and_missing_files(data_dir):
    client = create_app(data_dir).test_client()
    assert client.get("/api/ablation").get_json() == {"stages": []}
    r = client.get("/api/methodology")
    assert r.status_code == 503 and r.get_json()["error"] == "methodology_not_built"


def test_frontend_is_served(data_dir):
    client = create_app(data_dir).test_client()
    assert b"Vanagni" in client.get("/").data
    assert client.get("/static/app.js").status_code == 200
    r = client.get("/briefing")
    assert r.status_code == 200 and b"briefing" in r.data
    assert r.headers["X-Robots-Tag"] == "noindex, nofollow"


def test_regions_are_listed_and_selected(data_dir, tmp_path):
    """Every data endpoint takes region=<id>; no region means the first one listed."""
    other = tmp_path / "other"
    (other / "risk").mkdir(parents=True)
    (other / "ablation.json").write_text(json.dumps({"stages": ["odisha"]}))
    client = create_app({"uttarakhand": data_dir, "odisha": other},
                        notes={"odisha": "initial"}).test_client()
    assert client.get("/api/regions").get_json() == {
        "default": "uttarakhand",
        "regions": [{"id": "uttarakhand", "name": "Uttarakhand"},
                    {"id": "odisha", "name": "Odisha", "note": "initial"}]}
    assert client.get("/api/ablation").get_json() == {"stages": []}
    assert client.get("/api/ablation?region=odisha").get_json() == {"stages": ["odisha"]}
    r = client.get("/api/risk?region=odisha&date=2024-04-12")   # odisha has no risk files
    assert r.status_code == 503 and r.get_json()["error"] == "risk_not_built"
    r = client.get("/api/dates?region=nowhere")
    assert r.status_code == 400 and r.get_json()["error"] == "unknown_region"


def test_static_export_mirrors_the_api(data_dir, tmp_path):
    """The exported site carries exactly the files the API serves, one folder per region,
    and is marked static."""
    from wfpin.serve.export import export_site

    (data_dir / "methodology.json").write_text(json.dumps({"grid": {}}))
    (data_dir / "risk" / "2023-01-01.json").write_text("{}")  # outside every range: dropped
    out = tmp_path / "site"
    info = export_site({"uttarakhand": data_dir}, out)
    assert info == {"uttarakhand": {"days": 1, "seasons": [2024]}}
    # The new-fire analysis is optional: absent here, copied once it has been built.
    assert not (out / "data" / "uttarakhand" / "newfire.json").exists()
    (data_dir / "newfire.json").write_text(json.dumps({"k": 20}))
    export_site({"uttarakhand": data_dir}, out)
    assert json.loads((out / "data" / "uttarakhand" / "newfire.json").read_text()) == {"k": 20}
    for page in ("index.html", "briefing.html"):
        assert 'data-static="1"' in (out / page).read_text(), page
    assert json.loads((out / "data" / "regions.json").read_text()) == {
        "default": "uttarakhand", "regions": [{"id": "uttarakhand", "name": "Uttarakhand"}]}
    region = out / "data" / "uttarakhand"
    for name in ("ablation.json", "methodology.json", "risk/index.json", "risk/grid.geojson",
                 "risk/2024-04-12.json"):
        assert (region / name).exists(), name
    for name in ("static/app.js", "vercel.json"):
        assert (out / name).exists(), name
    assert not (region / "risk" / "2023-01-01.json").exists()
    with pytest.raises(FileNotFoundError):
        export_site({"empty": tmp_path / "empty"}, tmp_path / "site2")


def test_newfire_is_served_once_built(data_dir):
    client = create_app(data_dir).test_client()
    r = client.get("/api/newfire")
    assert r.status_code == 503 and r.get_json()["error"] == "newfire_not_built"
    (data_dir / "newfire.json").write_text(json.dumps({"k": 20}))
    assert client.get("/api/newfire").get_json() == {"k": 20}
