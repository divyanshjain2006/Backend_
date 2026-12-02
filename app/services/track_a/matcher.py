from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from datetime import datetime, time, timezone
from typing import Literal

from shapely.geometry import Polygon
from shapely.ops import transform as shapely_transform
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.domain import (
    CandidateAssociation,
    FireObservation,
    ObservationOpportunity,
    ProcessingRun,
)
from app.services.track_a.footprints import (
    SwathSpatialIndex,
    _get_utm_transformers,
    reconstruct_pixel_footprints,
    utm_epsg_for_point,
)
from app.services.track_b.grid import build_grid_cell_spec


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r_km * math.asin(min(1.0, math.sqrt(a)))


def _vza_penalty(vza: float | None) -> float:
    if vza is None or vza <= 45.0:
        return 1.0
    return max(0.4, 1.0 - 0.02 * (vza - 45.0))


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _ensure_footprints(obs: FireObservation) -> tuple[Polygon, Polygon]:
    if obs.footprint_wkt is not None and obs.psf_footprint_wkt is not None:
        return obs.footprint_wkt, obs.psf_footprint_wkt
    nom, psf, scan_km, track_km = reconstruct_pixel_footprints(
        latitude=obs.latitude,
        longitude=obs.longitude,
        sensor=obs.sensor,
        vza_deg=obs.vza,
        scan_km=obs.scan_size_km,
        track_km=obs.track_size_km,
    )
    obs.footprint_wkt = nom
    obs.psf_footprint_wkt = psf
    if obs.scan_size_km is None:
        obs.scan_size_km = scan_km
    if obs.track_size_km is None:
        obs.track_size_km = track_km
    return nom, psf


def run_bipartite_matching(
    db: Session,
    *,
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_dt: datetime,
    end_dt: datetime,
    method: Literal["BASELINE_HAVERSINE", "FOOTPRINT_PSF_GRAPH"] = "FOOTPRINT_PSF_GRAPH",
    max_dist_km: float = 2.0,
    max_delta_t_min: float = 30.0,
    max_boundary_dist_km: float = 0.25,
    tau_t_min: float = 15.0,
    resolution_deg: float = 0.05,
) -> tuple[ProcessingRun, list[CandidateAssociation], dict]:
    """Execute many-to-many bipartite MODIS-VIIRS matching and persist CandidateAssociations."""
    dt_start = _ensure_utc(start_dt)
    dt_end = _ensure_utc(end_dt)

    run = ProcessingRun(
        track_type="TRACK_A_MATCH",
        status="RUNNING",
        config_json={
            "bbox": {
                "min_lat": min_lat,
                "max_lat": max_lat,
                "min_lon": min_lon,
                "max_lon": max_lon,
            },
            "start_dt": dt_start.isoformat(),
            "end_dt": dt_end.isoformat(),
            "method": method,
            "max_dist_km": max_dist_km,
            "max_delta_t_min": max_delta_t_min,
            "max_boundary_dist_km": max_boundary_dist_km,
            "tau_t_min": tau_t_min,
        },
    )
    db.add(run)
    db.flush()

    try:
        obs_rows = list(
            db.scalars(
                select(FireObservation).where(
                    FireObservation.latitude >= min_lat,
                    FireObservation.latitude <= max_lat,
                    FireObservation.longitude >= min_lon,
                    FireObservation.longitude <= max_lon,
                    FireObservation.acq_datetime >= dt_start,
                    FireObservation.acq_datetime <= dt_end,
                )
            ).all()
        )

        modis_obs = [o for o in obs_rows if o.sensor.strip().upper() == "MODIS"]
        viirs_obs = [o for o in obs_rows if o.sensor.strip().upper() == "VIIRS"]

        modis_by_id = {o.id: o for o in modis_obs}
        viirs_by_id = {o.id: o for o in viirs_obs}

        # Ensure footprints exist for all observations in scope
        viirs_polys: dict[str, tuple[Polygon, Polygon]] = {}
        for v in viirs_obs:
            viirs_polys[v.id] = _ensure_footprints(v)

        modis_polys: dict[str, tuple[Polygon, Polygon]] = {}
        for m in modis_obs:
            modis_polys[m.id] = _ensure_footprints(m)

        # Build STRtree over VIIRS PSF footprints (slightly buffered for boundary tolerance)
        deg_tol = (max_dist_km if method == "BASELINE_HAVERSINE" else max_boundary_dist_km) / 111.0
        viirs_index = SwathSpatialIndex(
            [(v.id, viirs_polys[v.id][1].buffer(deg_tol)) for v in viirs_obs]
        )

        raw_edges: list[dict] = []
        for m in modis_obs:
            m_nom, m_psf = modis_polys[m.id]
            m_time = _ensure_utc(m.acq_datetime)
            epsg = utm_epsg_for_point(m.latitude, m.longitude)
            to_utm, _ = _get_utm_transformers(epsg)

            m_nom_utm = shapely_transform(to_utm.transform, m_nom)
            m_psf_utm = shapely_transform(to_utm.transform, m_psf)

            candidate_v_ids = viirs_index.query_bbox(m_psf.buffer(deg_tol))
            for v_id in candidate_v_ids:
                v = viirs_by_id[v_id]
                v_time = _ensure_utc(v.acq_datetime)
                delta_t_min = abs((m_time - v_time).total_seconds()) / 60.0
                if delta_t_min > max_delta_t_min:
                    continue

                if method == "BASELINE_HAVERSINE":
                    dist_km = _haversine_km(m.latitude, m.longitude, v.latitude, v.longitude)
                    if dist_km > max_dist_km:
                        continue
                    spatial_score = max(0.0, 1.0 - (dist_km / max(max_dist_km, 1e-6)))
                    edge_score = spatial_score * math.exp(-delta_t_min / max(tau_t_min, 1e-6))
                    raw_edges.append(
                        {
                            "modis_obs_id": m.id,
                            "viirs_obs_id": v.id,
                            "delta_t_min": round(delta_t_min, 4),
                            "centroid_dist_km": round(dist_km, 4),
                            "iou": 0.0,
                            "o_small": 0.0,
                            "psf_weighted_overlap": 0.0,
                            "edge_score": round(min(1.0, max(0.0, edge_score)), 4),
                        }
                    )
                else:
                    v_nom, v_psf = viirs_polys[v.id]
                    v_nom_utm = shapely_transform(to_utm.transform, v_nom)
                    v_psf_utm = shapely_transform(to_utm.transform, v_psf)

                    boundary_dist_km = m_psf_utm.distance(v_psf_utm) / 1000.0
                    if boundary_dist_km > max_boundary_dist_km:
                        continue

                    centroid_dist_km = m_nom_utm.centroid.distance(v_nom_utm.centroid) / 1000.0

                    inter_nom = m_nom_utm.intersection(v_nom_utm).area
                    union_nom = m_nom_utm.union(v_nom_utm).area
                    iou = (inter_nom / union_nom) if union_nom > 0.0 else 0.0

                    min_nom_area = min(m_nom_utm.area, v_nom_utm.area)
                    o_small = (inter_nom / min_nom_area) if min_nom_area > 0.0 else 0.0

                    inter_psf = m_psf_utm.intersection(v_psf_utm).area
                    min_psf_area = min(m_psf_utm.area, v_psf_utm.area)
                    psf_overlap = (inter_psf / min_psf_area) if min_psf_area > 0.0 else 0.0

                    spatial_term = max(o_small, psf_overlap)
                    if spatial_term <= 0.0 and boundary_dist_km <= max_boundary_dist_km:
                        # Small boundary proximity score when polygons nearly touch
                        spatial_term = 0.25 * (1.0 - boundary_dist_km / max(max_boundary_dist_km, 1e-6))

                    edge_score = (
                        spatial_term
                        * math.exp(-delta_t_min / max(tau_t_min, 1e-6))
                        * _vza_penalty(m.vza)
                    )
                    raw_edges.append(
                        {
                            "modis_obs_id": m.id,
                            "viirs_obs_id": v.id,
                            "delta_t_min": round(delta_t_min, 4),
                            "centroid_dist_km": round(centroid_dist_km, 4),
                            "iou": round(iou, 4),
                            "o_small": round(o_small, 4),
                            "psf_weighted_overlap": round(psf_overlap, 4),
                            "edge_score": round(min(1.0, max(0.0, edge_score)), 4),
                        }
                    )

        # Build bipartite adjacency list & connected components via BFS
        adj: dict[str, list[str]] = defaultdict(list)
        for idx, edge in enumerate(raw_edges):
            m_node = f"M:{edge['modis_obs_id']}"
            v_node = f"V:{edge['viirs_obs_id']}"
            adj[m_node].append(v_node)
            adj[v_node].append(m_node)

        visited: set[str] = set()
        node_to_comp: dict[str, str] = {}
        comp_status: dict[str, str] = {}
        comp_counter = 0
        topology_counts: Counter[str] = Counter(
            {"SINGLE_CANDIDATE": 0, "MULTIPLE_CANDIDATES": 0, "AMBIGUOUS_GROUP": 0}
        )

        for node in list(adj.keys()):
            if node in visited:
                continue
            comp_counter += 1
            comp_id = f"COMP_{comp_counter:04d}"
            queue = deque([node])
            visited.add(node)
            comp_m: set[str] = set()
            comp_v: set[str] = set()

            while queue:
                curr = queue.popleft()
                node_to_comp[curr] = comp_id
                if curr.startswith("M:"):
                    comp_m.add(curr)
                else:
                    comp_v.add(curr)
                for nbr in adj[curr]:
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)

            if len(comp_m) == 1 and len(comp_v) == 1:
                status_label = "SINGLE_CANDIDATE"
            elif len(comp_m) == 1 or len(comp_v) == 1:
                status_label = "MULTIPLE_CANDIDATES"
            else:
                status_label = "AMBIGUOUS_GROUP"

            comp_status[comp_id] = status_label
            topology_counts[status_label] += 1

        associations: list[CandidateAssociation] = []
        for edge in raw_edges:
            m_node = f"M:{edge['modis_obs_id']}"
            v_node = f"V:{edge['viirs_obs_id']}"
            comp_id = node_to_comp[m_node]
            assoc = CandidateAssociation(
                run_id=run.id,
                modis_obs_id=edge["modis_obs_id"],
                viirs_obs_id=edge["viirs_obs_id"],
                method=method,
                component_id=comp_id,
                relationship_status=comp_status[comp_id],
                modis_degree=len(adj[m_node]),
                viirs_degree=len(adj[v_node]),
                delta_t_min=edge["delta_t_min"],
                centroid_dist_km=edge["centroid_dist_km"],
                iou=edge["iou"],
                o_small=edge["o_small"],
                psf_weighted_overlap=edge["psf_weighted_overlap"],
                edge_score=edge["edge_score"],
            )
            associations.append(assoc)

        db.add_all(associations)

        # Summarize UNMATCHED observations and link to ObservationOpportunity state if available
        matched_m_ids = {e["modis_obs_id"] for e in raw_edges}
        matched_v_ids = {e["viirs_obs_id"] for e in raw_edges}
        unmatched_obs = [o for o in modis_obs if o.id not in matched_m_ids] + [
            o for o in viirs_obs if o.id not in matched_v_ids
        ]

        opp_rows = list(
            db.scalars(
                select(ObservationOpportunity).where(
                    ObservationOpportunity.date_utc >= dt_start.date(),
                    ObservationOpportunity.date_utc <= dt_end.date(),
                )
            ).all()
        )
        opp_lookup = {
            (r.grid_cell_id, r.date_utc, r.sensor.strip().upper()): r.opportunity_state
            for r in opp_rows
        }

        unmatched_by_opp: Counter[str] = Counter()
        for u in unmatched_obs:
            spec = build_grid_cell_spec(u.latitude, u.longitude, resolution_deg)
            u_date = _ensure_utc(u.acq_datetime).date()
            # Check counterpart sensor's opportunity state if available, else own state
            counterpart = "VIIRS" if u.sensor.strip().upper() == "MODIS" else "MODIS"
            opp_state = opp_lookup.get(
                (spec.grid_cell_id, u_date, counterpart),
                opp_lookup.get((spec.grid_cell_id, u_date, u.sensor.strip().upper()), "UNKNOWN"),
            )
            unmatched_by_opp[opp_state] += 1

        summary = {
            "total_modis": len(modis_obs),
            "total_viirs": len(viirs_obs),
            "total_edges": len(associations),
            "total_components": comp_counter,
            "component_topology": dict(topology_counts),
            "unmatched_count": len(unmatched_obs),
            "unmatched_opportunity_breakdown": dict(unmatched_by_opp),
        }

        run.status = "COMPLETED"
        run.completed_at = datetime.now(timezone.utc)
        run.diagnostics_json = summary
        db.commit()
        db.refresh(run)
        return run, associations, summary

    except Exception:
        run.status = "FAILED"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise
