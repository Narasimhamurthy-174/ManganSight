"""Tests for Flask REST backend endpoints (Phase 15)."""
import json
import pytest
from backend.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def _parse_strict_json(raw_bytes: bytes):
    return json.loads(
        raw_bytes.decode("utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {c}")),
    )


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = _parse_strict_json(res.data)
    assert data["status"] == "healthy"
    assert "scientific_disclaimer" in data
    assert data["data_mode"] == "MIXED"


def test_prospectivity_and_map_cells(client):
    res_summary = client.get("/api/prospectivity")
    assert res_summary.status_code == 200
    summary = _parse_strict_json(res_summary.data)
    assert summary["priority_a_cells"] == 7255
    assert summary["stepout_candidate_cells"] == 1895

    res_cells = client.get("/api/prospectivity/map-cells")
    assert res_cells.status_code == 200
    cells_data = _parse_strict_json(res_cells.data)
    assert "cells" in cells_data
    assert len(cells_data["cells"]) > 1000
    assert any(str(c.get("priority_class", "")).startswith("Priority A") for c in cells_data["cells"])


def test_zones_and_priority(client):
    res = client.get("/api/zones")
    assert res.status_code == 200
    data = _parse_strict_json(res.data)
    assert "known_belt_zones" in data
    assert "stepout_candidate_zones" in data
    assert len(data["stepout_candidate_zones"]) == 17
    assert len(data["stepout_polygons"]) == 17
    assert len(data["belt_polygons"]) == 13

    res_p = client.get("/api/exploration-priority")
    assert res_p.status_code == 200
    p_data = _parse_strict_json(res_p.data)
    assert p_data["priority_a_cells"] == 7255
    assert p_data["stepout_candidates"] == 1895


def test_production_endpoints(client):
    res_hist = client.get("/api/production/history")
    assert res_hist.status_code == 200
    hist = _parse_strict_json(res_hist.data)
    assert len(hist["real_monthly"]) > 0
    assert len(hist["simulated_weekly_summary"]) > 0
    assert len(hist["fy_comparison"]) == 3
    assert len(hist["mine_level_comparison"]) == 4

    res_fc = client.get("/api/production/forecast?horizon=8")
    assert res_fc.status_code == 200
    fc = _parse_strict_json(res_fc.data)
    assert len(fc["forecast"]) == 8
    assert fc["label"] == "model-based scenario estimate"

    res_risk = client.get("/api/production/risk")
    assert res_risk.status_code == 200
    risk = _parse_strict_json(res_risk.data)
    assert risk["risk_level"] in ("LOW", "MEDIUM", "HIGH")
    assert "primary_drivers" in risk


def test_scenario_and_recommendations(client):
    payload = {
        "scenario_type": "downtime_reduced",
        "parameters": {"reduction_pct": 20.0}
    }
    res_sc = client.post("/api/scenario", json=payload)
    assert res_sc.status_code == 200
    sc_data = _parse_strict_json(res_sc.data)
    assert sc_data["scenario_production_tonnes"] > 0
    assert "range_tonnes" in sc_data

    res_rec = client.get("/api/recommendations")
    assert res_rec.status_code == 200
    recs = _parse_strict_json(res_rec.data)
    assert len(recs["recommendations"]) > 0
    assert "Potential actions for consideration" in recs["framing"]


def test_explainability_and_data_sources(client):
    res_exp = client.get("/api/model/explainability")
    assert res_exp.status_code == 200
    exp = _parse_strict_json(res_exp.data)
    assert "exploration_models" in exp
    assert "production_models" in exp

    res_ds = client.get("/api/data-sources")
    assert res_ds.status_code == 200
    ds = _parse_strict_json(res_ds.data)
    assert len(ds["registry"]) > 0


def test_frontend_dashboard_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"ManganSight" in res.data
    assert b"Executive Overview" in res.data
    assert b"Objective 1" in res.data
    assert b"Objective 2" in res.data
    assert b"Objective 3" in res.data
    assert b"GIS Map Legend" in res.data
    assert b"sidebar-collapse" in res.data
    assert b"chart-fullscreen-modal" in res.data

    res_css = client.get("/styles.css")
    assert res_css.status_code == 200
    assert b"--bg-primary" in res_css.data

    res_js = client.get("/app.js")
    assert res_js.status_code == 200
    assert b"initNavigation" in res_js.data

    res_hero = client.get("/assets/hero-mining.svg")
    assert res_hero.status_code == 200
    assert b"<svg" in res_hero.data

    res_topo = client.get("/assets/topo-bg.svg")
    assert res_topo.status_code == 200
    assert b"<svg" in res_topo.data
