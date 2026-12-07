"""Data service for backend API.

Caches processed final artifacts and connects exploration and production pipelines.
All returned structures strictly declare their data_class and data_mode and guarantee RFC 8259 JSON compliance.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
import yaml

from src.common.config import PROJECT_ROOT
from src.production.data_layer import load_real_moil_production
from src.production.simulator import simulate_mine_operations
from src.production.models import BaselineMovingAverage
from src.production.risk_engine import evaluate_shortfall_risk
from src.scenarios.simulator import run_scenario
from src.recommendations.engine import generate_recommendations


def _sanitize_value(v: Any) -> Any:
    """Convert NaN/Inf/Timestamp/NumPy scalars into strictly valid JSON primitives."""
    if v is None:
        return None
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(v).strftime("%Y-%m-%d")
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        val = float(v)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, float) and pd.isna(v):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _df_to_clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Serialize a DataFrame into JSON-safe Python dicts with zero NaN values."""
    if df.empty:
        return []
    records = df.to_dict(orient="records")
    return [{k: _sanitize_value(v) for k, v in rec.items()} for rec in records]


def _compute_hull_polygon(coords: np.ndarray) -> list[list[float]]:
    """Return a closed [lat, lon] polygon ring from a cluster of points."""
    if len(coords) == 0:
        return []
    if len(coords) < 3:
        lat_min, lon_min = coords.min(axis=0)
        lat_max, lon_max = coords.max(axis=0)
        pad = 0.0025
        return [
            [float(lat_min - pad), float(lon_min - pad)],
            [float(lat_min - pad), float(lon_max + pad)],
            [float(lat_max + pad), float(lon_max + pad)],
            [float(lat_max + pad), float(lon_min - pad)],
        ]
    try:
        hull = ConvexHull(coords)
        pts = coords[hull.vertices]
        return [[round(float(lat), 5), round(float(lon), 5)] for lat, lon in pts]
    except Exception:
        lat_min, lon_min = coords.min(axis=0)
        lat_max, lon_max = coords.max(axis=0)
        pad = 0.002
        return [
            [float(lat_min - pad), float(lon_min - pad)],
            [float(lat_min - pad), float(lon_max + pad)],
            [float(lat_max + pad), float(lon_max + pad)],
            [float(lat_max + pad), float(lon_min - pad)],
        ]


class DataService:
    _instance: DataService | None = None

    def __init__(self):
        self.final_dir = PROJECT_ROOT / "data" / "final"
        self.raw_dir = PROJECT_ROOT / "data" / "raw"
        self.metadata_dir = PROJECT_ROOT / "data" / "metadata"

        # Load registry
        self.registry = self._load_registry()

        # Load zones
        self.zones_df = pd.read_csv(self.final_dir / "zones.csv") if (self.final_dir / "zones.csv").exists() else pd.DataFrame()
        self.stepout_df = pd.read_csv(self.final_dir / "stepout_zones.csv") if (self.final_dir / "stepout_zones.csv").exists() else pd.DataFrame()

        # Load boundary
        boundary_path = self.raw_dir / "boundary" / "balaghat_district.geojson"
        if boundary_path.exists():
            with open(boundary_path, "r", encoding="utf-8") as f:
                self.boundary_geojson = json.load(f)
        else:
            self.boundary_geojson = None

        # Load verified ground-truth manganese deposits and occurrences (USGS MRDS)
        occ_path = PROJECT_ROOT / "data" / "interim" / "occurrences_mrds_usable.csv"
        if occ_path.exists():
            occ_df = pd.read_csv(occ_path)
            records = []
            for _, r in occ_df.iterrows():
                loc = str(r["locality"]).strip()
                if "Bharweli" in loc:
                    name = "Bharweli (Balaghat Mine)"
                elif "Tirodi" in loc:
                    name = f"Tirodi Mine ({loc})"
                elif "Ukwa" in loc:
                    name = f"Ukwa Mine ({loc})"
                elif "Sitapatore" in loc:
                    name = f"Sitapatore Mine ({loc})"
                else:
                    name = f"{loc} Occurrence"

                records.append({
                    "id": int(r["occurrence_id"]) if pd.notna(r["occurrence_id"]) else 0,
                    "name": name,
                    "locality": loc,
                    "latitude": round(float(r["latitude"]), 5),
                    "longitude": round(float(r["longitude"]), 5),
                    "state": str(r.get("state", "Madhya Pradesh")),
                    "source": "USGS MRDS / GSI Records",
                    "data_class": "REAL",
                })
            self.occurrences = records
        else:
            self.occurrences = []

        # Pre-cache real production & weather
        self.real_production_df = load_real_moil_production()
        raw_prod_path = self.raw_dir / "production" / "moil_monthly_production.csv"
        self.raw_production_df = pd.read_csv(raw_prod_path) if raw_prod_path.exists() else pd.DataFrame()

        # Simulated production baseline
        self.sim_production_df = simulate_mine_operations(seed=42, start_year=2024, end_year=2025)

        # Quick-lookup cache for prospectivity cells & zone hulls
        self._cell_cache: dict[str, dict[str, Any]] = {}
        self.stepout_polygons: list[dict[str, Any]] = []
        self.belt_polygons: list[dict[str, Any]] = []
        self._load_top_cells()

    @classmethod
    def get_instance(cls) -> DataService:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_registry(self) -> list[dict[str, Any]]:
        reg_path = self.metadata_dir / "dataset_registry.yaml"
        if reg_path.exists():
            with open(reg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                return data.get("datasets", [])
        return []

    def _load_top_cells(self):
        cells_path = self.final_dir / "prospectivity_cells.csv"
        if not cells_path.exists():
            self.summary_stats = {}
            self.map_sample_df = pd.DataFrame()
            return

        df = pd.read_csv(cells_path)

        # Normalize matching: prospectivity_cells.csv uses 'Priority A (top 5%)' and 'Priority B (next 15%)'
        p_str = df["priority_class"].astype(str)
        priority_a = df[p_str.str.startswith("Priority A", na=False)]
        priority_b = df[p_str.str.startswith("Priority B", na=False)]
        stepouts = df[df["stepout_candidate"] == True]

        # Cache detailed records for top Priority A and step-out cells
        for _, row in pd.concat([priority_a.head(600), stepouts.head(600)]).iterrows():
            cid = str(row["cell_id"])
            self._cell_cache[cid] = {k: _sanitize_value(v) for k, v in row.to_dict().items()}

        self.summary_stats = {
            "total_cells": int(len(df)),
            "assessed_cells": int((df["confidence_tier"] != "Not assessed").sum()),
            "inside_aoa_cells": int((df["inside_aoa"] == True).sum()),
            "priority_a_cells": int(len(priority_a)),
            "priority_b_cells": int(len(priority_b)),
            "stepout_candidate_cells": int(len(stepouts)),
            "confidence_distribution": {str(k): int(v) for k, v in df["confidence_tier"].value_counts().to_dict().items()},
            "data_mode": "MIXED",
            "data_class": "MODEL_OUTPUT",
        }

        # Build convex hull polygons for every Step-Out Zone so prediction areas show unmistakably on the map
        if not stepouts.empty and "stepout_zone_id" in stepouts.columns:
            sz_meta = {}
            if not self.stepout_df.empty:
                sz_meta = self.stepout_df.set_index("zone_rank").to_dict(orient="index")

            for zid, grp in stepouts.groupby("stepout_zone_id"):
                zid_int = int(zid)
                if zid_int <= 0:
                    continue
                coords = grp[["latitude", "longitude"]].to_numpy(dtype=float)
                ring = _compute_hull_polygon(coords)
                meta = sz_meta.get(zid_int, {})
                self.stepout_polygons.append({
                    "zone_rank": zid_int,
                    "polygon": ring,
                    "n_cells": int(len(grp)),
                    "area_km2": float(meta.get("area_km2", round(len(grp) * 0.0625, 2))),
                    "centroid_lat": float(meta.get("centroid_lat", grp["latitude"].mean())),
                    "centroid_lon": float(meta.get("centroid_lon", grp["longitude"].mean())),
                    "mean_prospectivity_pct": float(meta.get("mean_prospectivity_pct", grp["prospectivity_pct"].mean())),
                    "min_dist_to_known_km": float(meta.get("min_dist_to_known_km", grp["dist_to_known_km"].min())),
                    "main_driver": str(meta.get("main_driver", "iron_ratio_r5km (+)")),
                })

        # Build convex hull polygons for Known Belt Zones
        if "zone_id" in df.columns:
            z_cells = df[df["zone_id"] > 0]
            z_meta = {}
            if not self.zones_df.empty:
                z_meta = self.zones_df.set_index("zone_rank").to_dict(orient="index")

            for zid, grp in z_cells.groupby("zone_id"):
                zid_int = int(zid)
                coords = grp[["latitude", "longitude"]].to_numpy(dtype=float)
                ring = _compute_hull_polygon(coords)
                meta = z_meta.get(zid_int, {})
                self.belt_polygons.append({
                    "zone_rank": zid_int,
                    "polygon": ring,
                    "n_cells": int(len(grp)),
                    "area_km2": float(meta.get("area_km2", round(len(grp) * 0.0625, 2))),
                    "centroid_lat": float(meta.get("centroid_lat", grp["latitude"].mean())),
                    "centroid_lon": float(meta.get("centroid_lon", grp["longitude"].mean())),
                    "zone_type": str(meta.get("zone_type", "known belt")),
                    "mean_priority": float(meta.get("mean_priority", 0.95)),
                })

        # Keep ALL 1,895 stepout cells + rich sample of Priority A (1,600) + Priority B (500)
        sample_priority_a = priority_a.sample(min(len(priority_a), 1600), random_state=42)
        sample_priority_b = priority_b.sample(min(len(priority_b), 500), random_state=42)
        self.map_sample_df = pd.concat([stepouts, sample_priority_a, sample_priority_b]).drop_duplicates(subset=["cell_id"])

    def get_prospectivity_summary(self) -> dict[str, Any]:
        return self.summary_stats

    def get_cell_detail(self, cell_id: str) -> dict[str, Any] | None:
        if cell_id in self._cell_cache:
            item = self._cell_cache[cell_id].copy()
            item["scientific_note"] = "Prospectivity represents statistical surface/terrain association; not subsurface reserve confirmation."
            item["data_class"] = "MODEL_OUTPUT"
            item["data_mode"] = "DERIVED"
            return item

        cells_path = self.final_dir / "prospectivity_cells.csv"
        chunk_iter = pd.read_csv(cells_path, chunksize=10000)
        for chunk in chunk_iter:
            matched = chunk[chunk["cell_id"] == cell_id]
            if not matched.empty:
                rec = {k: _sanitize_value(v) for k, v in matched.iloc[0].to_dict().items()}
                self._cell_cache[cell_id] = rec
                rec["scientific_note"] = "Prospectivity represents statistical surface/terrain association; not subsurface reserve confirmation."
                rec["data_class"] = "MODEL_OUTPUT"
                rec["data_mode"] = "DERIVED"
                return rec
        return None

    def get_map_cells(self) -> list[dict[str, Any]]:
        cols = [
            "cell_id", "latitude", "longitude", "prospectivity_index", "prospectivity_pct",
            "confidence_tier", "priority_class", "dist_to_known_km",
            "top_driver", "stepout_candidate", "zone_id", "stepout_zone_id"
        ]
        available_cols = [c for c in cols if c in self.map_sample_df.columns]
        return _df_to_clean_records(self.map_sample_df[available_cols])

    def get_zones(self) -> dict[str, Any]:
        return {
            "known_belt_zones": _df_to_clean_records(self.zones_df),
            "stepout_candidate_zones": _df_to_clean_records(self.stepout_df),
            "stepout_polygons": self.stepout_polygons,
            "belt_polygons": self.belt_polygons,
            "data_class": "MODEL_OUTPUT",
            "data_mode": "DERIVED",
        }

    def get_occurrences(self) -> list[dict[str, Any]]:
        return self.occurrences

    def get_production_history(self) -> dict[str, Any]:
        real_df = self.real_production_df.copy()
        real_df["period_label"] = real_df["period"].dt.strftime("%Y-%m")
        real_df["period"] = real_df["period"].dt.strftime("%Y-%m-%d")

        weekly_df = self.sim_production_df.groupby("week_ending").agg(
            total_actual_tonnes=("actual_production_tonnes", "sum"),
            total_baseline_tonnes=("planned_baseline_tonnes", "sum"),
            shortfall_tonnes=("shortfall_amount_tonnes", "sum"),
            avg_availability_pct=("effective_availability_pct", "mean"),
            avg_rain_mm=("weekly_rain_mm", "mean"),
        ).reset_index().tail(52)
        weekly_df["week_ending"] = weekly_df["week_ending"].dt.strftime("%Y-%m-%d")

        # Mine-wise Goal vs Achieved aggregation
        mine_summary_df = self.sim_production_df.groupby(["mine_id", "mine_name", "mine_type"]).agg(
            avg_weekly_actual_tonnes=("actual_production_tonnes", "mean"),
            avg_weekly_goal_tonnes=("planned_baseline_tonnes", "mean"),
            avg_shortfall_pct=("shortfall_pct", "mean"),
            avg_availability_pct=("effective_availability_pct", "mean"),
        ).reset_index()

        # Fiscal Year Goal vs Achieved summary from real MOIL disclosures
        fy_comparison = [
            {"label": "FY2024-25 Actual", "value_lakh_tonnes": 18.02, "type": "Achieved"},
            {"label": "FY2025-26 Actual", "value_lakh_tonnes": 19.07, "type": "Achieved"},
            {"label": "FY2025-26 Target Goal", "value_lakh_tonnes": 22.00, "type": "Goal"},
        ]

        return {
            "real_monthly": _df_to_clean_records(real_df),
            "simulated_weekly_summary": _df_to_clean_records(weekly_df),
            "mine_level_comparison": _df_to_clean_records(mine_summary_df),
            "fy_comparison": fy_comparison,
            "data_mode": "MIXED",
        }

    def get_production_forecast(self, horizon_weeks: int = 12) -> dict[str, Any]:
        weekly_totals = self.sim_production_df.groupby("week_ending")["actual_production_tonnes"].sum().to_numpy()
        planned_weekly = self.sim_production_df.groupby("week_ending")["planned_baseline_tonnes"].sum().iloc[-1]

        ma = BaselineMovingAverage(window=4).fit(weekly_totals)
        forecast_vals = ma.predict(horizon_weeks)

        last_date = self.sim_production_df["week_ending"].max()
        forecast_dates = pd.date_range(last_date + pd.Timedelta(days=7), periods=horizon_weeks, freq="W-MON")

        forecast_items = []
        for dt, val in zip(forecast_dates, forecast_vals):
            lower = val * 0.94
            upper = val * 1.06
            forecast_items.append({
                "week_ending": dt.strftime("%Y-%m-%d"),
                "forecast_tonnes": round(float(val), 1),
                "lower_bound_tonnes": round(float(lower), 1),
                "upper_bound_tonnes": round(float(upper), 1),
                "planned_baseline_tonnes": round(float(planned_weekly), 1),
            })

        return {
            "horizon_weeks": horizon_weeks,
            "forecast": forecast_items,
            "label": "model-based scenario estimate",
            "data_class": "MODEL_OUTPUT",
            "data_mode": "SIMULATED",
        }

    def get_production_risk(self) -> dict[str, Any]:
        latest_weeks = self.sim_production_df.groupby("week_ending").agg(
            actual=("actual_production_tonnes", "sum"),
            baseline=("planned_baseline_tonnes", "sum"),
            rain=("weekly_rain_mm", "mean"),
            downtime=("unplanned_downtime_hrs", "mean"),
            soil=("mean_soil_water", "mean"),
        ).tail(4)

        mean_act = float(latest_weeks["actual"].mean())
        mean_base = float(latest_weeks["baseline"].mean())
        mean_rain = float(latest_weeks["rain"].mean())
        mean_dt = float(latest_weeks["downtime"].mean())
        mean_soil = float(latest_weeks["soil"].mean())

        risk_res = evaluate_shortfall_risk(
            predicted_production=mean_act,
            planned_baseline=mean_base,
            recent_rain_mm=mean_rain,
            recent_downtime_hrs=mean_dt,
            recent_soil_water=mean_soil,
        )
        risk_res["data_class"] = "SIMULATED"
        risk_res["data_mode"] = "SIMULATED"
        return risk_res

    def execute_scenario(self, scenario_type: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
        latest = self.sim_production_df.groupby("week_ending").agg(
            actual=("actual_production_tonnes", "sum"),
            baseline=("planned_baseline_tonnes", "sum"),
        ).iloc[-1]

        return run_scenario(
            baseline_production=float(latest["actual"]),
            planned_baseline=float(latest["baseline"]),
            scenario_type=scenario_type,
            parameters=parameters,
        )

    def get_recommendations(self) -> dict[str, Any]:
        risk_data = self.get_production_risk()

        top_stepout = self.stepout_df.iloc[0].to_dict() if not self.stepout_df.empty else None
        stepout_zone_data = None
        if top_stepout:
            stepout_zone_data = {
                "zone_id": f"SO-{int(top_stepout.get('zone_rank', 1)):02d}",
                "confidence_tier": "Medium",
                "is_stepout": True,
                "dist_to_record_km": float(top_stepout.get("min_dist_to_known_km", 21.8)),
                "area_km2": float(top_stepout.get("area_km2", 12.4)),
            }

        recs = generate_recommendations(
            production_risk_data=risk_data,
            prospectivity_zone_data=stepout_zone_data,
        )
        return {
            "recommendations": recs,
            "framing": "Potential actions for consideration (transparent, rule-based; no autonomous control)",
            "data_mode": "MIXED",
            "data_class": "MODEL_OUTPUT",
        }

    def get_model_explainability(self) -> dict[str, Any]:
        return {
            "exploration_models": {
                "primary_model": "Logistic Regression with 5 km smoothing",
                "top_features": [
                    {"feature": "iron_ratio_r5km", "importance_drop_auc": 0.14, "description": "Smoothed red/blue reflectance ratio (surface soil/regolith proxy)"},
                    {"feature": "elevation_m_r5km", "importance_drop_auc": 0.08, "description": "Smoothed regional elevation gradient"},
                    {"feature": "slope_deg_r5km", "importance_drop_auc": 0.02, "description": "Regional terrain slope"},
                    {"feature": "ndvi_r5km", "importance_drop_auc": -0.01, "description": "Vegetation index (minimal standalone discrimination)"},
                ],
                "finding": "iron_ratio carries the predominant surface skill under spatial cross-validation. Proximity to known deposits remains the strongest overall spatial predictor.",
            },
            "production_models": {
                "primary_drivers": [
                    {"driver": "heavy_rain_days", "attribution_pct": 42.0, "description": "Rainfall events >= 25 mm/day causing pit flooding & road softness"},
                    {"driver": "unplanned_downtime_hrs", "attribution_pct": 36.0, "description": "Equipment breakdown and mechanical availability loss"},
                    {"driver": "soil_water_saturation", "attribution_pct": 14.0, "description": "Root-zone saturation hindering opencast haulage"},
                    {"driver": "scheduled_maintenance", "attribution_pct": 8.0, "description": "Routine weekly servicing allocation"},
                ]
            },
            "wording_standard": "All feature relations are described as 'associated with', never 'causes'.",
            "data_class": "MODEL_OUTPUT",
            "data_mode": "MIXED",
        }
