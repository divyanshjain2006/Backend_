from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, time, timezone
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.models.domain import FireObservation, GridCalendarCell, ProcessingRun
from app.services.track_b.calibration import (
    CalibrationModel,
    fit_empirical_bayes_calibration,
    is_observation_invalid_qc,
)
from app.services.track_b.grid import (
    CellDayAggregate,
    aggregate_active_cell_days,
    classify_day_night_lst,
    build_grid_cell_spec,
)


def _circular_doy_distance(doy_a: int, doy_b: int) -> int:
    diff = abs(doy_a - doy_b)
    return min(diff, 366 - diff)


def _compute_jump_reduction_pct(
    cell_days: list[CellDayAggregate],
    harmonized_values: list[float],
    viirs_launch_date: date = date(2012, 1, 20),
) -> dict[str, float | None]:
    """Measure pre- vs. post-2012 VIIRS launch step-jump reduction (raw pixels vs. harmonized)."""
    pre_raw_by_date: dict[date, float] = defaultdict(float)
    post_raw_by_date: dict[date, float] = defaultdict(float)
    pre_harm_by_date: dict[date, float] = defaultdict(float)
    post_harm_by_date: dict[date, float] = defaultdict(float)

    for agg, harm_val in zip(cell_days, harmonized_values):
        raw_pixels = float(agg.raw_modis_pixels + agg.raw_viirs_pixels)
        if agg.date_utc < viirs_launch_date:
            pre_raw_by_date[agg.date_utc] += raw_pixels
            pre_harm_by_date[agg.date_utc] += harm_val
        else:
            post_raw_by_date[agg.date_utc] += raw_pixels
            post_harm_by_date[agg.date_utc] += harm_val

    if not pre_raw_by_date or not post_raw_by_date:
        return {
            "pre_viirs_mean_raw_pixels": None,
            "post_viirs_mean_raw_pixels": None,
            "pre_viirs_mean_harmonized": None,
            "post_viirs_mean_harmonized": None,
            "raw_jump_ratio": None,
            "harmonized_jump_ratio": None,
            "jump_reduction_pct": None,
        }

    pre_raw_mean = float(np.mean(list(pre_raw_by_date.values())))
    post_raw_mean = float(np.mean(list(post_raw_by_date.values())))
    pre_harm_mean = float(np.mean(list(pre_harm_by_date.values())))
    post_harm_mean = float(np.mean(list(post_harm_by_date.values())))

    raw_jump = abs(post_raw_mean - pre_raw_mean) / pre_raw_mean if pre_raw_mean > 0 else 0.0
    harm_jump = abs(post_harm_mean - pre_harm_mean) / pre_harm_mean if pre_harm_mean > 0 else 0.0

    if raw_jump > 1e-9:
        reduction_pct = ((raw_jump - harm_jump) / raw_jump) * 100.0
    else:
        reduction_pct = 0.0

    return {
        "pre_viirs_mean_raw_pixels": round(pre_raw_mean, 4),
        "post_viirs_mean_raw_pixels": round(post_raw_mean, 4),
        "pre_viirs_mean_harmonized": round(pre_harm_mean, 4),
        "post_viirs_mean_harmonized": round(post_harm_mean, 4),
        "raw_jump_ratio": round(raw_jump, 4),
        "harmonized_jump_ratio": round(harm_jump, 4),
        "jump_reduction_pct": round(reduction_pct, 2),
    }


def run_track_b_calendar(
    db: Session,
    *,
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_date: date,
    end_date: date,
    resolution_deg: float = 0.05,
    calibration_start: date = date(2012, 1, 20),
    calibration_end: date = date(2021, 12, 31),
    n_boot: int = 500,
    doy_window_days: int = 7,
    random_seed: int = 42,
) -> tuple[ProcessingRun, CalibrationModel, list[GridCalendarCell]]:
    """Execute Track B calibration + coverage-aware calendar aggregation and persist results."""
    config_payload: dict[str, Any] = {
        "bbox": {
            "min_lat": min_lat,
            "max_lat": max_lat,
            "min_lon": min_lon,
            "max_lon": max_lon,
        },
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "resolution_deg": resolution_deg,
        "calibration_start": calibration_start.isoformat(),
        "calibration_end": calibration_end.isoformat(),
        "n_boot": n_boot,
        "doy_window_days": doy_window_days,
    }
    run = ProcessingRun(
        track_type="TRACK_B_CALENDAR",
        status="RUNNING",
        config_json=config_payload,
    )
    db.add(run)
    db.flush()

    try:
        # Query all observations in bounding box covering both calendar & calibration windows
        query_start = min(start_date, calibration_start)
        query_end = max(end_date, calibration_end)
        dt_start = datetime.combine(query_start, time.min, tzinfo=timezone.utc)
        dt_end = datetime.combine(query_end, time.max, tzinfo=timezone.utc)

        stmt = (
            select(FireObservation)
            .options(joinedload(FireObservation.qc_result), joinedload(FireObservation.raw_asset))
            .where(
                FireObservation.latitude >= min_lat,
                FireObservation.latitude <= max_lat,
                FireObservation.longitude >= min_lon,
                FireObservation.longitude <= max_lon,
                FireObservation.acq_datetime >= dt_start,
                FireObservation.acq_datetime <= dt_end,
            )
        )
        all_obs = list(db.scalars(stmt).unique().all())

        # 1. Fit Empirical Bayes calibration on stable Aqua MODIS + VIIRS overlap window
        cal_model = fit_empirical_bayes_calibration(
            all_obs,
            resolution_deg=resolution_deg,
            calibration_start=calibration_start,
            calibration_end=calibration_end,
            n_boot=n_boot,
            random_seed=random_seed,
        )

        # 2. Filter observations for calendar period (exclude INVALID QC)
        calendar_obs: list[FireObservation] = []
        usable_modis_keys: set[tuple[str, date, str]] = set()

        for obs in all_obs:
            obs_date = obs.acq_datetime.date()
            if obs_date < start_date or obs_date > end_date:
                continue
            if is_observation_invalid_qc(obs):
                continue

            calendar_obs.append(obs)
            if obs.sensor.strip().upper() == "MODIS" and not obs.is_drifted_orbit:
                spec = build_grid_cell_spec(obs.latitude, obs.longitude, resolution_deg)
                dn = classify_day_night_lst(obs.acq_datetime, obs.longitude)
                usable_modis_keys.add((spec.grid_cell_id, obs_date, dn))

        cell_day_map = aggregate_active_cell_days(calendar_obs, resolution_deg=resolution_deg)
        sorted_aggs = sorted(
            cell_day_map.values(),
            key=lambda a: (a.date_utc, a.spec.grid_cell_id, a.day_night),
        )

        # 3. Compute harmonized cell-days and 95% block-bootstrap CIs
        harmonized_vals: list[float] = []
        ci_lows: list[float] = []
        ci_highs: list[float] = []

        for agg in sorted_aggs:
            key = (agg.spec.grid_cell_id, agg.date_utc, agg.day_night)
            modis_usable = key in usable_modis_keys
            val, lo, hi = cal_model.get_ratio_and_ci(
                grid_cell_id=agg.spec.grid_cell_id,
                season=agg.season,
                day_night=agg.day_night,
                raw_modis_cell_days=agg.raw_modis_cell_days,
                raw_viirs_cell_days=agg.raw_viirs_cell_days,
                modis_is_usable=modis_usable,
            )
            harmonized_vals.append(val)
            ci_lows.append(lo)
            ci_highs.append(hi)

        # 4. Compute DOY +/- 7-day climatology and z_score_anomaly
        # Index (cell_id, day_night) -> list[(doy, harmonized_val)]
        cell_doy_series: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
        regional_doy_series: list[tuple[int, float]] = []

        for agg, h_val in zip(sorted_aggs, harmonized_vals):
            doy = agg.date_utc.timetuple().tm_yday
            cell_doy_series[(agg.spec.grid_cell_id, agg.day_night)].append((doy, h_val))
            regional_doy_series.append((doy, h_val))

        z_scores: list[float] = []
        for agg, h_val in zip(sorted_aggs, harmonized_vals):
            doy = agg.date_utc.timetuple().tm_yday
            local_samples = [
                v
                for d_other, v in cell_doy_series[(agg.spec.grid_cell_id, agg.day_night)]
                if _circular_doy_distance(doy, d_other) <= doy_window_days
            ]
            samples = (
                local_samples
                if len(local_samples) >= 3
                else [
                    v
                    for d_other, v in regional_doy_series
                    if _circular_doy_distance(doy, d_other) <= doy_window_days
                ]
            )
            if len(samples) >= 2:
                mean_c = float(np.mean(samples))
                std_c = float(np.std(samples, ddof=1))
                z_val = (h_val - mean_c) / std_c if std_c > 1e-6 else 0.0
            else:
                z_val = 0.0
            z_scores.append(round(z_val, 4))

        # 5. Persist GridCalendarCell rows
        orm_cells: list[GridCalendarCell] = []
        for agg, h_val, lo, hi, z_val in zip(
            sorted_aggs, harmonized_vals, ci_lows, ci_highs, z_scores
        ):
            cell = GridCalendarCell(
                run_id=run.id,
                grid_cell_id=agg.spec.grid_cell_id,
                date_utc=agg.date_utc,
                day_night=agg.day_night,
                season=agg.season,
                cell_lat=agg.spec.cell_lat,
                cell_lon=agg.spec.cell_lon,
                footprint_wkt=agg.spec.polygon,
                min_lat=agg.spec.min_lat,
                min_lon=agg.spec.min_lon,
                max_lat=agg.spec.max_lat,
                max_lon=agg.spec.max_lon,
                raw_modis_cell_days=agg.raw_modis_cell_days,
                raw_viirs_cell_days=agg.raw_viirs_cell_days,
                raw_modis_pixels=agg.raw_modis_pixels,
                raw_viirs_pixels=agg.raw_viirs_pixels,
                harmonized_cell_days=round(h_val, 6),
                ci_lower_95=round(lo, 6),
                ci_upper_95=round(hi, 6),
                clear_sky_fraction=agg.clear_sky_fraction,
                z_score_anomaly=z_val,
            )
            orm_cells.append(cell)

        db.add_all(orm_cells)

        jump_stats = _compute_jump_reduction_pct(sorted_aggs, harmonized_vals)
        run.status = "COMPLETED"
        run.completed_at = datetime.now(timezone.utc)
        run.diagnostics_json = {
            "prior_mean_mu0": round(cal_model.prior_mean_mu0, 6),
            "between_cell_var_tau2": round(cal_model.between_cell_var_tau2, 6),
            "within_cell_var_sigma2": round(cal_model.within_cell_var_sigma2, 6),
            "shrinkage_kappa": round(cal_model.shrinkage_kappa, 4),
            "calibration_strata_count": len(cal_model.strata),
            "excluded_drifted_count": cal_model.excluded_drifted_count,
            "excluded_invalid_qc_count": cal_model.excluded_invalid_qc_count,
            "calendar_cell_days_count": len(orm_cells),
            **jump_stats,
        }
        db.commit()
        db.refresh(run)
        return run, cal_model, orm_cells

    except Exception:
        run.status = "FAILED"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise
