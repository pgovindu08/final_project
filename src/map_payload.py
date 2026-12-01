"""
Build JSON data payloads that are embedded in the interactive map HTML
for the address search feature.

build_tract_payload -- GeoJSON FeatureCollection (121 tracts, one feature per
                       tract, geometry + all result-card data as properties).
                       Guaranteed JSON-serializable with no NaN or Inf values.

build_node_grid     -- Compact walking-distance grid for address-level lookup
                       (stretch goal). Snaps 91 k graph nodes to a 0.005-degree
                       grid and keeps the minimum walking distance per cell.
"""

import math

# Knox County, TN bounding box (WGS-84)
GRID_MINLAT = 35.80
GRID_MAXLAT = 36.22
GRID_MINLON = -84.45
GRID_MAXLON = -83.52
GRID_STEP   = 0.005   # ~500 m per cell


def _safe(val, default=None):
    """
    Return val if it is a finite, non-NaN, usable scalar.
    Return default for None, NaN, Inf, pd.NA, pd.NaT, or any
    other non-finite value.  Preserves str, bool, int cleanly.
    """
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip() or default
    # pandas NA / NaT / numpy nan all pass pd.isna
    try:
        import pandas as pd
        if pd.isna(val):
            return default
    except (ImportError, TypeError, ValueError):
        pass
    # Numeric coercion
    try:
        import numpy as np
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating,)):
            v = float(val)
            return default if (math.isnan(v) or math.isinf(v)) else v
    except ImportError:
        pass
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return int(val) if isinstance(val, int) else f
    except (TypeError, ValueError):
        return val


def build_tract_payload(tracts_gdf, access_df, tracts_meta=None,
                        health_df=None, nearest_store_names=None,
                        nearest_store_coords=None):
    """
    Build a GeoJSON FeatureCollection for the in-browser address search.

    Every feature carries a 'properties' dict with all data needed for the
    result card. No NaN or Inf values leak into the output; missing data is
    null in the JSON.

    Parameters
    ----------
    tracts_gdf          : GeoDataFrame, EPSG:4326, column GEOID
    access_df           : DataFrame with [tract_id, walking_classification,
                          straight_line_classification, walking_dist_miles,
                          straight_line_dist_miles, disagrees]
    tracts_meta         : optional DataFrame [tract_id, is_urban, population,
                          is_low_income]
    health_df           : optional DataFrame [tract_id, diabetes_pct]
    nearest_store_names  : optional dict {tract_id (str): store_name (str)}
    nearest_store_coords : optional dict {tract_id (str): (lat, lon)}

    Returns
    -------
    dict -- GeoJSON FeatureCollection (JSON-serializable, no NaN)
    """
    merged = tracts_gdf[["GEOID", "geometry"]].copy()
    merged = merged.merge(
        access_df.rename(columns={"tract_id": "GEOID"}),
        on="GEOID", how="left",
    )
    if tracts_meta is not None:
        merged = merged.merge(
            tracts_meta.rename(columns={"tract_id": "GEOID"}),
            on="GEOID", how="left",
        )
    if health_df is not None:
        merged = merged.merge(
            health_df.rename(columns={"tract_id": "GEOID"}),
            on="GEOID", how="left",
        )

    features = []
    for _, row in merged.iterrows():
        geoid = str(row["GEOID"])
        props = {
            "tract_id":                     geoid,
            "walking_classification":       _safe(row.get("walking_classification"), "unknown"),
            "straight_line_classification": _safe(row.get("straight_line_classification"), "unknown"),
            "walking_dist_miles":           _safe(row.get("walking_dist_miles")),
            "straight_line_dist_miles":     _safe(row.get("straight_line_dist_miles")),
            "disagrees":                    bool(_safe(row.get("disagrees"), False)),
            "is_urban":                     bool(_safe(row.get("is_urban"), True)),
            "is_low_income":                bool(_safe(row.get("is_low_income"), False)),
            "population":                   _safe(row.get("population")),
            "diabetes_pct":                 _safe(row.get("diabetes_pct")),
            "nearest_store_name":           None,
            "nearest_store_lat":            None,
            "nearest_store_lon":            None,
        }
        if nearest_store_names:
            props["nearest_store_name"] = nearest_store_names.get(geoid)
        if nearest_store_coords:
            coords = nearest_store_coords.get(geoid)
            if coords:
                props["nearest_store_lat"] = _safe(coords[0])
                props["nearest_store_lon"] = _safe(coords[1])
        features.append({
            "type":       "Feature",
            "id":         geoid,
            "geometry":   row["geometry"].__geo_interface__,
            "properties": props,
        })

    return {"type": "FeatureCollection", "features": features}


def build_node_grid(G_ox, nearest_dist, nearest_store,
                    store_name_by_node=None, crs_meters="EPSG:32617"):
    """
    Build a compact spatial walking-distance grid for address-level lookup.

    Converts each projected graph node back to WGS-84, snaps it to the
    nearest 0.005-degree cell, and keeps the minimum walking distance per
    cell. Store names are stored as a deduplicated index to save space.

    Parameters
    ----------
    G_ox               : OSMnx projected graph (nodes have x, y in meters)
    nearest_dist       : dict {node_id: distance_miles}
    nearest_store      : dict {node_id: store_node_id}
    store_name_by_node : optional dict {store_node_id: store_name (str)}
    crs_meters         : EPSG string of the graph projection

    Returns
    -------
    dict with keys: minlat, minlon, step, rows, cols,
                    stores (list of store name strings),
                    distances (flat list of float or null),
                    store_indices (flat list of int or null)
    """
    from pyproj import Transformer

    transformer = Transformer.from_crs(crs_meters, "EPSG:4326", always_xy=True)

    rows = math.ceil((GRID_MAXLAT - GRID_MINLAT) / GRID_STEP) + 1
    cols = math.ceil((GRID_MAXLON - GRID_MINLON) / GRID_STEP) + 1

    # (r, c) -> (dist_miles, store_name_or_None)
    best = {}

    for node_id, data in G_ox.nodes(data=True):
        d = nearest_dist.get(node_id)
        if d is None or math.isinf(d):
            continue
        lon, lat = transformer.transform(data["x"], data["y"])
        r = round((lat - GRID_MINLAT) / GRID_STEP)
        c = round((lon - GRID_MINLON) / GRID_STEP)
        if 0 <= r < rows and 0 <= c < cols:
            if (r, c) not in best or d < best[(r, c)][0]:
                sname = None
                if store_name_by_node:
                    snode = nearest_store.get(node_id)
                    if snode is not None:
                        sname = store_name_by_node.get(snode)
                best[(r, c)] = (d, sname)

    # Build deduplicated store name index
    store_set   = sorted({v[1] for v in best.values() if v[1] is not None})
    store_index = {name: i for i, name in enumerate(store_set)}

    flat_dists   = []
    flat_indices = []
    for r in range(rows):
        for c in range(cols):
            cell = best.get((r, c))
            if cell is None:
                flat_dists.append(None)
                flat_indices.append(None)
            else:
                flat_dists.append(round(cell[0], 3))
                flat_indices.append(
                    store_index[cell[1]] if cell[1] is not None else None
                )

    return {
        "minlat":        GRID_MINLAT,
        "minlon":        GRID_MINLON,
        "step":          GRID_STEP,
        "rows":          rows,
        "cols":          cols,
        "stores":        store_set,
        "distances":     flat_dists,
        "store_indices": flat_indices,
    }
