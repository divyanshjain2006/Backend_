from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Iterable

import numpy as np

from app.models.domain import FireObservation
from app.services.track_b.grid import CellDayAggregate, aggregate_active_cell_days


@dataclass(frozen=True)
class StratumCalibration:
    """Empirical Bayes calibrated VIIRS-to-MODIS ratio and bootstrap distribution."""

    stratum_key: tuple[str, str, str]  # (grid_cell_id, season, day_night)
    raw_ratio: float | None
    shrunk_ratio: float
    shrinkage_weight: float
    sample_size_n: int
    boot_ratios: np.ndarray  # shape (n_boot,)


@dataclass
class CalibrationModel:
    """Fitted Track B Empirical Bayes calibration model anchored to Aqua MODIS."""

    prior_mean_mu0: float
    between_cell_var_tau2: float
    within_cell_var_sigma2: float
    shrinkage_kappa: float
    n_boot: int
    calibration_start: date
    calibration_end: date
    excluded_drifted_count: int
    excluded_invalid_qc_count: int
    strata: dict[tuple[str, str, str], StratumCalibration]
    prior_boot_means: np.ndarray  # shape (n_boot,)

    def get_ratio_and_ci(
        self,
        *,
        grid_cell_id: str,
        season: str,
        day_night: str,
        raw_modis_cell_days: float,
        raw_viirs_cell_days: float,
        modis_is_usable: bool = True,
    ) -> tuple[float, float, float]:
        """Compute (harmonized_cell_days, ci_lower_95, ci_upper_95) for a cell-day."""
        key = (grid_cell_id, season, day_night)
        stratum = self.strata.get(key)
        r_hat = stratum.shrunk_ratio if stratum is not None else self.prior_mean_mu0
        r_boot = stratum.boot_ratios if stratum is not None else self.prior_boot_means

        has_modis = modis_is_usable and raw_modis_cell_days > 0.0
        has_viirs = raw_viirs_cell_days > 0.0

        if has_modis and not has_viirs:
            val = float(raw_modis_cell_days)
            return val, val, val

        if has_viirs and not has_modis:
            val = float(r_hat * raw_viirs_cell_days)
            boot_vals = r_boot * raw_viirs_cell_days
        elif has_modis and has_viirs:
            val = float(0.5 * (raw_modis_cell_days + r_hat * raw_viirs_cell_days))
            boot_vals = 0.5 * (raw_modis_cell_days + r_boot * raw_viirs_cell_days)
        else:
            return 0.0, 0.0, 0.0

        ci_low = float(np.percentile(boot_vals, 2.5))
        ci_high = float(np.percentile(boot_vals, 97.5))
        # Guarantee monotonic bracket around the point estimate
        ci_low = min(ci_low, val)
        ci_high = max(ci_high, val)
        return val, ci_low, ci_high


def is_observation_invalid_qc(obs: FireObservation) -> bool:
    """Return True if an observation is marked INVALID in QCResult or extra_attributes."""
    if obs.qc_result is not None and obs.qc_result.qc_status.upper() == "INVALID":
        return True
    if obs.extra_attributes and str(obs.extra_attributes.get("qc_status", "")).upper() == "INVALID":
        return True
    return False


def filter_calibration_observations(
    observations: Iterable[FireObservation],
    calibration_start: date,
    calibration_end: date,
) -> tuple[list[FireObservation], int, int]:
    """Filter observations to stable Aqua MODIS + VIIRS records within the overlap window.

    Strictly excludes:
    - Any observation with is_drifted_orbit == True
    - Any observation with QCResult.qc_status == 'INVALID'
    - Non-Aqua MODIS platforms (anchors baseline to Aqua MODIS)
    """
    filtered: list[FireObservation] = []
    excluded_drifted = 0
    excluded_invalid = 0

    for obs in observations:
        obs_date = obs.acq_datetime.date()
        if obs_date < calibration_start or obs_date > calibration_end:
            continue

        if is_observation_invalid_qc(obs):
            excluded_invalid += 1
            continue

        if obs.is_drifted_orbit:
            excluded_drifted += 1
            continue

        sensor_upper = obs.sensor.strip().upper()
        platform_lower = obs.platform.strip().lower()
        if sensor_upper == "MODIS" and platform_lower != "aqua":
            # Anchor historical calibration strictly to Aqua MODIS
            continue

        if sensor_upper in ("MODIS", "VIIRS"):
            filtered.append(obs)

    return filtered, excluded_drifted, excluded_invalid


def fit_empirical_bayes_calibration(
    observations: Iterable[FireObservation],
    *,
    resolution_deg: float = 0.05,
    calibration_start: date = date(2012, 1, 20),
    calibration_end: date = date(2021, 12, 31),
    n_boot: int = 500,
    random_seed: int = 42,
) -> CalibrationModel:
    """Fit Empirical Bayes partial-pooling calibration with day-block bootstrap CIs."""
    clean_obs, excluded_drifted, excluded_invalid = filter_calibration_observations(
        observations, calibration_start, calibration_end
    )
    cell_days = aggregate_active_cell_days(clean_obs, resolution_deg=resolution_deg)

    # Group CellDayAggregates by stratum (grid_cell_id, season, day_night) and by date block
    by_stratum: dict[tuple[str, str, str], list[CellDayAggregate]] = defaultdict(list)
    by_date: dict[date, list[CellDayAggregate]] = defaultdict(list)

    for agg in cell_days.values():
        key = (agg.spec.grid_cell_id, agg.season, agg.day_night)
        by_stratum[key].append(agg)
        by_date[agg.date_utc].append(agg)

    # Regional prior mean mu0 = sum(M_i) / sum(V_i) across all overlap cell-days
    total_m = sum(agg.raw_aqua_cell_days for agg in cell_days.values())
    total_v = sum(agg.raw_viirs_cell_days for agg in cell_days.values())
    mu0 = (total_m / total_v) if total_v > 0.0 else 1.0

    # Stratum-level raw ratios r_i and sample sizes n_i
    raw_ratios: list[float] = []
    weights_v: list[float] = []
    within_vars: list[float] = []

    stratum_stats: dict[tuple[str, str, str], tuple[float | None, int]] = {}
    for key, aggs in by_stratum.items():
        sum_m = sum(a.raw_aqua_cell_days for a in aggs)
        sum_v = sum(a.raw_viirs_cell_days for a in aggs)
        n_i = sum(1 for a in aggs if a.raw_viirs_cell_days > 0.0 or a.raw_aqua_cell_days > 0.0)
        if sum_v > 0.0:
            r_i = sum_m / sum_v
            raw_ratios.append(r_i)
            weights_v.append(sum_v)
            stratum_stats[key] = (r_i, n_i)
            if n_i > 1:
                day_ratios = [
                    a.raw_aqua_cell_days / a.raw_viirs_cell_days
                    for a in aggs
                    if a.raw_viirs_cell_days > 0.0
                ]
                if len(day_ratios) > 1:
                    within_vars.append(float(np.var(day_ratios, ddof=1)))
        else:
            stratum_stats[key] = (None, n_i)

    # Between-cell variance tau^2 and within-cell variance sigma^2 -> kappa
    if len(raw_ratios) >= 2:
        w_arr = np.asarray(weights_v, dtype=np.float64)
        r_arr = np.asarray(raw_ratios, dtype=np.float64)
        tau2 = float(np.average((r_arr - mu0) ** 2, weights=w_arr))
    else:
        tau2 = 0.0

    sigma2 = float(np.mean(within_vars)) if within_vars else max(mu0 * 0.25, 0.05)

    if tau2 > 1e-6:
        kappa = float(np.clip(sigma2 / tau2, 1.0, 50.0))
    else:
        kappa = 5.0  # Safe fallback when between-cell variance is small

    # Day-level block bootstrap (resampling entire date_utc blocks)
    rng = np.random.default_rng(random_seed)
    unique_dates = sorted(by_date.keys())
    n_dates = len(unique_dates)

    # Pre-index per-date contributions for fast vectorized/looped bootstrap
    prior_boot_means = np.full(n_boot, mu0, dtype=np.float64)
    stratum_boot_m: dict[tuple[str, str, str], np.ndarray] = {
        k: np.zeros(n_boot, dtype=np.float64) for k in by_stratum
    }
    stratum_boot_v: dict[tuple[str, str, str], np.ndarray] = {
        k: np.zeros(n_boot, dtype=np.float64) for k in by_stratum
    }
    stratum_boot_n: dict[tuple[str, str, str], np.ndarray] = {
        k: np.zeros(n_boot, dtype=np.float64) for k in by_stratum
    }

    if n_dates > 0 and n_boot > 0:
        # Precompute per-date totals and per-date-stratum totals
        date_m = np.zeros(n_dates, dtype=np.float64)
        date_v = np.zeros(n_dates, dtype=np.float64)
        date_stratum_entries: list[list[tuple[tuple[str, str, str], float, float, int]]] = []

        for d_idx, d_val in enumerate(unique_dates):
            aggs = by_date[d_val]
            date_m[d_idx] = sum(a.raw_aqua_cell_days for a in aggs)
            date_v[d_idx] = sum(a.raw_viirs_cell_days for a in aggs)
            per_strat: dict[tuple[str, str, str], list[float]] = {}
            for a in aggs:
                sk = (a.spec.grid_cell_id, a.season, a.day_night)
                entry = per_strat.get(sk)
                if entry is None:
                    per_strat[sk] = [a.raw_aqua_cell_days, a.raw_viirs_cell_days, 1.0]
                else:
                    entry[0] += a.raw_aqua_cell_days
                    entry[1] += a.raw_viirs_cell_days
                    entry[2] += 1.0
            date_stratum_entries.append(
                [(sk, vals[0], vals[1], int(vals[2])) for sk, vals in per_strat.items()]
            )

        for b in range(n_boot):
            sampled_indices = rng.integers(0, n_dates, size=n_dates)
            boot_total_m = float(date_m[sampled_indices].sum())
            boot_total_v = float(date_v[sampled_indices].sum())
            prior_boot_means[b] = (boot_total_m / boot_total_v) if boot_total_v > 0.0 else mu0

            for d_idx in sampled_indices:
                for sk, m_val, v_val, n_val in date_stratum_entries[int(d_idx)]:
                    stratum_boot_m[sk][b] += m_val
                    stratum_boot_v[sk][b] += v_val
                    stratum_boot_n[sk][b] += n_val

    strata: dict[tuple[str, str, str], StratumCalibration] = {}
    for key, (r_i, n_i) in stratum_stats.items():
        if r_i is not None and n_i > 0:
            w_i = n_i / (n_i + kappa)
            r_hat = w_i * r_i + (1.0 - w_i) * mu0
        else:
            w_i = 0.0
            r_hat = mu0

        bm = stratum_boot_m[key]
        bv = stratum_boot_v[key]
        bn = stratum_boot_n[key]
        boot_ratios = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            if bv[b] > 0.0 and bn[b] > 0.0:
                wb = bn[b] / (bn[b] + kappa)
                rb = bm[b] / bv[b]
                boot_ratios[b] = wb * rb + (1.0 - wb) * prior_boot_means[b]
            else:
                boot_ratios[b] = prior_boot_means[b]

        strata[key] = StratumCalibration(
            stratum_key=key,
            raw_ratio=r_i,
            shrunk_ratio=float(r_hat),
            shrinkage_weight=float(w_i),
            sample_size_n=n_i,
            boot_ratios=boot_ratios,
        )

    return CalibrationModel(
        prior_mean_mu0=float(mu0),
        between_cell_var_tau2=float(tau2),
        within_cell_var_sigma2=float(sigma2),
        shrinkage_kappa=float(kappa),
        n_boot=n_boot,
        calibration_start=calibration_start,
        calibration_end=calibration_end,
        excluded_drifted_count=excluded_drifted,
        excluded_invalid_qc_count=excluded_invalid,
        strata=strata,
        prior_boot_means=prior_boot_means,
    )
