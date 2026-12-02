from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.domain import ObservationOpportunity, ProcessingRun
from app.services.track_a.frp_operator import run_frp_harmonization
from app.services.track_a.matcher import run_bipartite_matching
from app.services.track_b.calendar_engine import run_track_b_calendar


def run_sensitivity_sweep(
    db: Session,
    *,
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_dt: datetime,
    end_dt: datetime,
    spatial_thresholds_km: list[float] | None = None,
    temporal_windows_min: list[float] | None = None,
    method: Literal["BASELINE_HAVERSINE", "FOOTPRINT_PSF_GRAPH"] = "FOOTPRINT_PSF_GRAPH",
) -> tuple[ProcessingRun, list[dict[str, Any]]]:
    """Run controlled spatial-temporal sensitivity grid and persist ProcessingRun."""
    s_grid = spatial_thresholds_km or [0.5, 1.0, 2.0, 5.0]
    t_grid = temporal_windows_min or [5.0, 15.0, 30.0, 60.0, 120.0]

    exp_run = ProcessingRun(
        track_type="EXPERIMENT_SENSITIVITY",
        status="RUNNING",
        config_json={
            "bbox": {
                "min_lat": min_lat,
                "max_lat": max_lat,
                "min_lon": min_lon,
                "max_lon": max_lon,
            },
            "start_dt": start_dt.isoformat(),
            "end_dt": end_dt.isoformat(),
            "spatial_thresholds_km": s_grid,
            "temporal_windows_min": t_grid,
            "method": method,
        },
    )
    db.add(exp_run)
    db.flush()

    matrix: list[dict[str, Any]] = []
    try:
        for dist_km in s_grid:
            for dt_min in t_grid:
                _sub_run, assocs, summary = run_bipartite_matching(
                    db=db,
                    min_lat=min_lat,
                    max_lat=max_lat,
                    min_lon=min_lon,
                    max_lon=max_lon,
                    start_dt=start_dt,
                    end_dt=end_dt,
                    method=method,
                    max_dist_km=dist_km,
                    max_boundary_dist_km=dist_km,
                    max_delta_t_min=dt_min,
                )
                total_comps = max(summary["total_components"], 1)
                amb_count = summary["component_topology"].get("AMBIGUOUS_GROUP", 0)
                mean_dt = (
                    round(float(np.mean([a.delta_t_min for a in assocs])), 4)
                    if assocs
                    else 0.0
                )
                mean_psf = (
                    round(float(np.mean([a.psf_weighted_overlap for a in assocs])), 4)
                    if assocs
                    else 0.0
                )
                matrix.append(
                    {
                        "spatial_threshold_km": dist_km,
                        "temporal_window_min": dt_min,
                        "candidate_edges": len(assocs),
                        "unmatched_count": summary["unmatched_count"],
                        "total_components": summary["total_components"],
                        "ambiguous_group_count": amb_count,
                        "ambiguous_group_rate": round(amb_count / total_comps, 4),
                        "mean_delta_t_min": mean_dt,
                        "mean_psf_overlap": mean_psf,
                    }
                )

        exp_run.status = "COMPLETED"
        exp_run.completed_at = datetime.now(timezone.utc)
        exp_run.diagnostics_json = {
            "grid_points": len(matrix),
            "matrix": matrix,
        }
        db.commit()
        db.refresh(exp_run)
        return exp_run, matrix

    except Exception:
        exp_run.status = "FAILED"
        exp_run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise


def run_ablation_suite(
    db: Session,
    *,
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_dt: datetime,
    end_dt: datetime,
    calendar_start: date | None = None,
    calendar_end: date | None = None,
    n_boot: int = 100,
) -> tuple[ProcessingRun, dict[str, Any]]:
    """Run controlled A0-A5 ablation benchmark suite on the same input granules."""
    cal_start = calendar_start or start_dt.date()
    cal_end = calendar_end or end_dt.date()

    exp_run = ProcessingRun(
        track_type="EXPERIMENT_ABLATION",
        status="RUNNING",
        config_json={
            "bbox": {
                "min_lat": min_lat,
                "max_lat": max_lat,
                "min_lon": min_lon,
                "max_lon": max_lon,
            },
            "start_dt": start_dt.isoformat(),
            "end_dt": end_dt.isoformat(),
            "calendar_start": cal_start.isoformat(),
            "calendar_end": cal_end.isoformat(),
            "n_boot": n_boot,
        },
    )
    db.add(exp_run)
    db.flush()

    try:
        # A0: Full Proposed Framework (PSF Footprint Bipartite Graph + Sofiev FRP + EB Calendar)
        a0_match_run, a0_assocs, a0_match_sum = run_bipartite_matching(
            db=db,
            min_lat=min_lat,
            max_lat=max_lat,
            min_lon=min_lon,
            max_lon=max_lon,
            start_dt=start_dt,
            end_dt=end_dt,
            method="FOOTPRINT_PSF_GRAPH",
        )
        _a0_frp_run, _a0_meas, a0_frp_diag = run_frp_harmonization(
            db=db, match_run_id=a0_match_run.id
        )

        # A1: Point-distance baseline (BASELINE_HAVERSINE) vs PSF-buffered geometry
        _a1_match_run, a1_assocs, a1_match_sum = run_bipartite_matching(
            db=db,
            min_lat=min_lat,
            max_lat=max_lat,
            min_lon=min_lon,
            max_lon=max_lon,
            start_dt=start_dt,
            end_dt=end_dt,
            method="BASELINE_HAVERSINE",
        )

        # A2: Forced 1:1 nearest-neighbor pruning vs full Many-to-Many bipartite graph
        sorted_edges = sorted(a0_assocs, key=lambda e: e.edge_score, reverse=True)
        used_m: set[str] = set()
        used_v: set[str] = set()
        pruned_1_to_1 = []
        for edge in sorted_edges:
            if edge.modis_obs_id not in used_m and edge.viirs_obs_id not in used_v:
                used_m.add(edge.modis_obs_id)
                used_v.add(edge.viirs_obs_id)
                pruned_1_to_1.append(edge)

        # A3: Opportunity awareness summary
        opp_rows = list(
            db.scalars(
                select(ObservationOpportunity).where(
                    ObservationOpportunity.date_utc >= start_dt.date(),
                    ObservationOpportunity.date_utc <= end_dt.date(),
                )
            ).all()
        )
        opp_known = sum(1 for o in opp_rows if o.opportunity_state != "UNKNOWN")

        # A5: Drift-safe Empirical Bayes Cell-Days vs raw hotspot counts
        _cal_run, _cal_model, _cal_cells = run_track_b_calendar(
            db=db,
            min_lat=min_lat,
            max_lat=max_lat,
            min_lon=min_lon,
            max_lon=max_lon,
            start_date=cal_start,
            end_date=cal_end,
            n_boot=n_boot,
        )
        cal_diag = _cal_run.diagnostics_json or {}

        ablations: dict[str, Any] = {
            "A0_full_framework": {
                "match_run_id": a0_match_run.id,
                "edges": len(a0_assocs),
                "unmatched": a0_match_sum["unmatched_count"],
                "topology": a0_match_sum["component_topology"],
                "frp_operator": a0_frp_diag["operator_projected_comparison"],
                "jump_reduction_pct": cal_diag.get("jump_reduction_pct"),
            },
            "A1_point_baseline_vs_psf": {
                "baseline_edges": len(a1_assocs),
                "baseline_unmatched": a1_match_sum["unmatched_count"],
                "psf_graph_edges": len(a0_assocs),
                "psf_graph_unmatched": a0_match_sum["unmatched_count"],
                "edge_delta": len(a0_assocs) - len(a1_assocs),
            },
            "A2_forced_1to1_vs_many_to_many": {
                "forced_1to1_edges": len(pruned_1_to_1),
                "many_to_many_edges": len(a0_assocs),
                "edges_discarded_by_pruning": len(a0_assocs) - len(pruned_1_to_1),
                "ambiguous_groups_preserved": a0_match_sum["component_topology"].get(
                    "AMBIGUOUS_GROUP", 0
                ),
            },
            "A3_opportunity_awareness": {
                "total_opportunity_records": len(opp_rows),
                "l2_swath_classified_records": opp_known,
                "unmatched_explained_breakdown": a0_match_sum["unmatched_opportunity_breakdown"],
            },
            "A4_raw_vs_sofiev_frp_operator": {
                "raw": a0_frp_diag["raw_comparison"],
                "operator_projected": a0_frp_diag["operator_projected_comparison"],
            },
            "A5_raw_hotspots_vs_eb_cell_days": {
                "prior_mean_mu0": cal_diag.get("prior_mean_mu0"),
                "shrinkage_kappa": cal_diag.get("shrinkage_kappa"),
                "jump_reduction_pct": cal_diag.get("jump_reduction_pct"),
            },
        }

        exp_run.status = "COMPLETED"
        exp_run.completed_at = datetime.now(timezone.utc)
        exp_run.diagnostics_json = ablations
        db.commit()
        db.refresh(exp_run)
        return exp_run, ablations

    except Exception:
        exp_run.status = "FAILED"
        exp_run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise
