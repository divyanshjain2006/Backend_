from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from shapely.ops import transform as shapely_transform
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.domain import (
    CandidateAssociation,
    FireObservation,
    MeasurementResult,
    ObservationOpportunity,
    ProcessingRun,
)
from app.services.track_a.footprints import (
    _get_utm_transformers,
    reconstruct_pixel_footprints,
    utm_epsg_for_point,
)
from app.services.track_b.grid import build_grid_cell_spec, classify_day_night_lst

OPERATOR_VERSION = "SOFIEV_2026_V1"

# (lambda_slope_mw_per_km2, mu_intercept_mw, r0_mw, r1_mw_per_km2, a0_km2)
_SENSOR_DN_PARAMS: dict[tuple[str, str], tuple[float, float, float, float, float]] = {
    ("MODIS", "DAY"): (4.5, 1.2, 1.5, 0.8, 1.0),      # 5.7 MW at 1.0 km^2
    ("MODIS", "NIGHT"): (2.9, 0.8, 1.0, 0.6, 1.0),    # 3.7 MW at 1.0 km^2
    ("VIIRS", "DAY"): (20.0, 0.9, 0.8, 0.5, 0.14),    # 3.7 MW at 0.14 km^2
    ("VIIRS", "NIGHT"): (3.5, 0.21, 0.3, 0.3, 0.14),  # 0.7 MW at 0.14 km^2
}


def compute_footprint_area_km2(obs: FireObservation) -> float:
    """Compute planar pixel footprint area in km^2 using local UTM projection."""
    poly = obs.footprint_wkt
    if poly is None:
        poly, _, _, _ = reconstruct_pixel_footprints(
            latitude=obs.latitude,
            longitude=obs.longitude,
            sensor=obs.sensor,
            vza_deg=obs.vza,
            scan_km=obs.scan_size_km,
            track_km=obs.track_size_km,
        )
    epsg = utm_epsg_for_point(obs.latitude, obs.longitude)
    to_utm, _ = _get_utm_transformers(epsg)
    poly_utm = shapely_transform(to_utm.transform, poly)
    return round(max(poly_utm.area / 1_000_000.0, 0.01), 6)


def compute_detection_limit_mw(sensor: str, day_night: str, area_km2: float) -> float:
    """Compute pixel-area-dependent minimum detectable FRP: D_p = lambda * A_p + mu."""
    key = (sensor.strip().upper(), day_night.strip().upper())
    lam, mu, _, _, _ = _SENSOR_DN_PARAMS.get(key, _SENSOR_DN_PARAMS[("MODIS", "DAY")])
    return round(lam * area_km2 + mu, 4)


def compute_detection_response(
    frp_mw: float,
    sensor: str,
    day_night: str,
    area_km2: float,
) -> tuple[float, float]:
    """Compute (detection_limit_mw, sigmoid_response_xi_pix) for a given FRP and pixel area."""
    key = (sensor.strip().upper(), day_night.strip().upper())
    lam, mu, r0, r1, a0 = _SENSOR_DN_PARAMS.get(key, _SENSOR_DN_PARAMS[("MODIS", "DAY")])
    d_p = lam * area_km2 + mu
    r_p = max(0.25, r0 + r1 * (area_km2 - a0))
    exponent = max(-50.0, min(50.0, -(frp_mw - d_p) / r_p))
    xi_pix = 1.0 / (1.0 + math.exp(exponent))
    return round(d_p, 4), round(xi_pix, 6)


def _compute_regression_metrics(
    x_vals: list[float],
    y_vals: list[float],
) -> dict[str, float | None]:
    if not x_vals or len(x_vals) != len(y_vals):
        return {"bias": None, "mae": None, "rmse": None, "pearson_r": None}

    x_arr = np.asarray(x_vals, dtype=np.float64)
    y_arr = np.asarray(y_vals, dtype=np.float64)
    diff = y_arr - x_arr
    bias = float(np.mean(diff))
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))

    if len(x_vals) >= 2 and np.std(x_arr) > 1e-9 and np.std(y_arr) > 1e-9:
        pearson_r = float(np.corrcoef(x_arr, y_arr)[0, 1])
    else:
        pearson_r = None

    return {
        "bias": round(bias, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pearson_r": round(pearson_r, 4) if pearson_r is not None else None,
    }


def run_frp_harmonization(
    db: Session,
    *,
    match_run_id: str,
    resolution_deg: float = 0.05,
) -> tuple[ProcessingRun, list[MeasurementResult], dict[str, Any]]:
    """Apply Sofiev & Kouznetsov (2026) symmetric FRP operators on a matched bipartite run."""
    match_run = db.get(ProcessingRun, match_run_id)
    if match_run is None:
        raise ValueError(f"Matching ProcessingRun not found: {match_run_id}")

    run = ProcessingRun(
        track_type="TRACK_A_FRP_HARMONIZATION",
        status="RUNNING",
        config_json={
            "match_run_id": match_run_id,
            "operator_version": OPERATOR_VERSION,
            "resolution_deg": resolution_deg,
        },
    )
    db.add(run)
    db.flush()

    try:
        associations = list(
            db.scalars(
                select(CandidateAssociation).where(CandidateAssociation.run_id == match_run_id)
            ).all()
        )
        obs_ids: set[str] = set()
        by_component: dict[str, list[CandidateAssociation]] = defaultdict(list)
        for assoc in associations:
            obs_ids.add(assoc.modis_obs_id)
            obs_ids.add(assoc.viirs_obs_id)
            by_component[assoc.component_id].append(assoc)

        obs_map: dict[str, FireObservation] = {}
        if obs_ids:
            for obs in db.scalars(
                select(FireObservation).where(FireObservation.id.in_(obs_ids))
            ).all():
                obs_map[obs.id] = obs

        # Preload ObservationOpportunity valid_area_fraction by (grid_cell_id, date, sensor)
        opp_lookup: dict[tuple[str, Any, str], float | None] = {}
        for opp in db.scalars(select(ObservationOpportunity)).all():
            opp_lookup[(opp.grid_cell_id, opp.date_utc, opp.sensor.strip().upper())] = (
                opp.valid_area_fraction
            )

        # Compute grid-level FRP dominance ratio (max_frp / sum_frp) per cell
        cell_frps: dict[str, list[float]] = defaultdict(list)
        obs_cell_id: dict[str, str] = {}
        for obs in obs_map.values():
            spec = build_grid_cell_spec(obs.latitude, obs.longitude, resolution_deg)
            obs_cell_id[obs.id] = spec.grid_cell_id
            if obs.frp_raw is not None:
                cell_frps[spec.grid_cell_id].append(obs.frp_raw)

        cell_dominance: dict[str, float | None] = {}
        for cid, vals in cell_frps.items():
            total = sum(vals)
            cell_dominance[cid] = round(max(vals) / total, 4) if total > 0.0 else None

        results: list[MeasurementResult] = []
        raw_modis_comp: list[float] = []
        raw_viirs_comp: list[float] = []
        proj_modis_comp: list[float] = []
        proj_viirs_comp: list[float] = []
        processed_obs_ids: set[str] = set()

        for comp_id, edges in sorted(by_component.items()):
            comp_m_ids = sorted({e.modis_obs_id for e in edges})
            comp_v_ids = sorted({e.viirs_obs_id for e in edges})

            m_objs = [obs_map[mid] for mid in comp_m_ids if mid in obs_map]
            v_objs = [obs_map[vid] for vid in comp_v_ids if vid in obs_map]

            m_areas = [compute_footprint_area_km2(m) for m in m_objs]
            v_areas = [compute_footprint_area_km2(v) for v in v_objs]
            mean_m_area = float(np.mean(m_areas)) if m_areas else 1.0
            mean_v_area = float(np.mean(v_areas)) if v_areas else 0.14

            m_total_frp = sum(m.frp_raw for m in m_objs if m.frp_raw is not None)
            v_total_frp = sum(v.frp_raw for v in v_objs if v.frp_raw is not None)
            has_both_raw = any(m.frp_raw is not None for m in m_objs) and any(
                v.frp_raw is not None for v in v_objs
            )

            comp_m_proj_sum = 0.0
            comp_v_proj_sum = 0.0

            # Project MODIS observations through VIIRS detection response
            for m, m_area in zip(m_objs, m_areas):
                dn = classify_day_night_lst(m.acq_datetime, m.longitude)
                d_own, xi_own = compute_detection_response(
                    m.frp_raw or 0.0, "MODIS", dn, m_area
                )
                _, xi_cross = compute_detection_response(
                    m.frp_raw or 0.0, "VIIRS", dn, mean_v_area
                )
                frp_proj = round(m.frp_raw * xi_cross, 4) if m.frp_raw is not None else None
                if frp_proj is not None:
                    comp_m_proj_sum += frp_proj

                if m.id not in processed_obs_ids:
                    processed_obs_ids.add(m.id)
                    cid = obs_cell_id[m.id]
                    beta_ret = opp_lookup.get((cid, m.acq_datetime.date(), "MODIS"))
                    results.append(
                        MeasurementResult(
                            run_id=run.id,
                            observation_id=m.id,
                            operator_version=OPERATOR_VERSION,
                            target_sensor="VIIRS",
                            footprint_area_km2=m_area,
                            detection_limit_mw=d_own,
                            detection_prob=xi_own,
                            frp_raw=m.frp_raw,
                            frp_projected=frp_proj,
                            is_i4_saturated=m.is_i4_saturated,
                            grid_cell_id=cid,
                            valid_area_fraction=beta_ret,
                            grid_dominance_ratio=cell_dominance.get(cid),
                            notes_json={"component_id": comp_id, "day_night": dn},
                        )
                    )

            # Project VIIRS observations through MODIS detection response
            for v, v_area in zip(v_objs, v_areas):
                dn = classify_day_night_lst(v.acq_datetime, v.longitude)
                d_own, xi_own = compute_detection_response(
                    v.frp_raw or 0.0, "VIIRS", dn, v_area
                )
                _, xi_cross = compute_detection_response(
                    v.frp_raw or 0.0, "MODIS", dn, mean_m_area
                )
                frp_proj = round(v.frp_raw * xi_cross, 4) if v.frp_raw is not None else None
                if frp_proj is not None:
                    comp_v_proj_sum += frp_proj

                if v.id not in processed_obs_ids:
                    processed_obs_ids.add(v.id)
                    cid = obs_cell_id[v.id]
                    beta_ret = opp_lookup.get((cid, v.acq_datetime.date(), "VIIRS"))
                    results.append(
                        MeasurementResult(
                            run_id=run.id,
                            observation_id=v.id,
                            operator_version=OPERATOR_VERSION,
                            target_sensor="MODIS",
                            footprint_area_km2=v_area,
                            detection_limit_mw=d_own,
                            detection_prob=xi_own,
                            frp_raw=v.frp_raw,
                            frp_projected=frp_proj,
                            is_i4_saturated=v.is_i4_saturated,
                            grid_cell_id=cid,
                            valid_area_fraction=beta_ret,
                            grid_dominance_ratio=cell_dominance.get(cid),
                            notes_json={
                                "component_id": comp_id,
                                "day_night": dn,
                                "saturation_warning": v.is_i4_saturated,
                            },
                        )
                    )

            if has_both_raw:
                raw_modis_comp.append(m_total_frp)
                raw_viirs_comp.append(v_total_frp)
                proj_modis_comp.append(comp_m_proj_sum)
                proj_viirs_comp.append(comp_v_proj_sum)

        db.add_all(results)

        diagnostics = {
            "operator_version": OPERATOR_VERSION,
            "match_run_id": match_run_id,
            "results_count": len(results),
            "paired_components_evaluated": len(raw_modis_comp),
            "saturated_viirs_count": sum(
                1 for r in results if r.target_sensor == "MODIS" and r.is_i4_saturated
            ),
            "raw_comparison": _compute_regression_metrics(raw_modis_comp, raw_viirs_comp),
            "operator_projected_comparison": _compute_regression_metrics(
                proj_modis_comp, proj_viirs_comp
            ),
        }

        run.status = "COMPLETED"
        run.completed_at = datetime.now(timezone.utc)
        run.diagnostics_json = diagnostics
        db.commit()
        db.refresh(run)
        return run, results, diagnostics

    except Exception:
        run.status = "FAILED"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise
