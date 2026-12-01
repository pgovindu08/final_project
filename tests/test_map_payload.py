"""
Tests for src/map_payload.py.

Verifies:
  - build_tract_payload returns a valid GeoJSON FeatureCollection
  - Every feature has the required result-card fields
  - No NaN or Inf values leak into the JSON output
  - nearest_store_names are carried through correctly
  - build_node_grid returns the expected structure (mocked graph)
"""

import json
import math

import pandas as pd
import pytest

from map_payload import build_tract_payload, build_node_grid, _safe

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def toy_tracts_gdf():
    """Two-tract GeoDataFrame in EPSG:4326 with minimal polygons."""
    import geopandas as gpd
    from shapely.geometry import Polygon

    polys = [
        Polygon([(-84.0, 36.0), (-83.9, 36.0), (-83.9, 36.1), (-84.0, 36.1)]),
        Polygon([(-83.9, 36.0), (-83.8, 36.0), (-83.8, 36.1), (-83.9, 36.1)]),
    ]
    return gpd.GeoDataFrame(
        {"GEOID": ["47093000100", "47093000200"]},
        geometry=polys,
        crs="EPSG:4326",
    )


@pytest.fixture
def toy_access_df():
    return pd.DataFrame([
        {
            "tract_id": "47093000100",
            "walking_classification": "low_access",
            "straight_line_classification": "adequate_access",
            "walking_dist_miles": 1.5,
            "straight_line_dist_miles": 0.8,
            "disagrees": True,
        },
        {
            "tract_id": "47093000200",
            "walking_classification": "adequate_access",
            "straight_line_classification": "adequate_access",
            "walking_dist_miles": 0.4,
            "straight_line_dist_miles": 0.3,
            "disagrees": False,
        },
    ])


@pytest.fixture
def toy_tracts_meta():
    return pd.DataFrame([
        {"tract_id": "47093000100", "is_urban": True, "is_low_income": False, "population": 3000.0},
        {"tract_id": "47093000200", "is_urban": True, "is_low_income": False, "population": 1500.0},
    ])


@pytest.fixture
def toy_health_df():
    return pd.DataFrame([
        {"tract_id": "47093000100", "diabetes_pct": 11.2},
        {"tract_id": "47093000200", "diabetes_pct": 9.5},
    ])


# ---------------------------------------------------------------------------
# _safe helper
# ---------------------------------------------------------------------------

class TestSafe:
    def test_none_returns_default(self):
        assert _safe(None) is None
        assert _safe(None, 99) == 99

    def test_nan_returns_default(self):
        assert _safe(float("nan")) is None
        assert _safe(float("nan"), 0.0) == 0.0

    def test_inf_returns_default(self):
        assert _safe(float("inf")) is None
        assert _safe(float("-inf"), -1) == -1

    def test_valid_float(self):
        assert _safe(3.14) == pytest.approx(3.14)

    def test_valid_int(self):
        assert _safe(42) == 42
        assert isinstance(_safe(42), int)

    def test_bool_preserved(self):
        assert _safe(True)  is True
        assert _safe(False) is False

    def test_string_ok(self):
        assert _safe("KROGER") == "KROGER"

    def test_empty_string_returns_default(self):
        assert _safe("", "default") == "default"
        assert _safe("   ", None) is None

    def test_pandas_na(self):
        assert _safe(pd.NA) is None
        assert _safe(pd.NA, 7) == 7

    def test_pandas_nat(self):
        import numpy as np
        assert _safe(np.nan) is None


# ---------------------------------------------------------------------------
# build_tract_payload structure
# ---------------------------------------------------------------------------

class TestBuildTractPayload:
    def test_returns_feature_collection(self, toy_tracts_gdf, toy_access_df):
        payload = build_tract_payload(toy_tracts_gdf, toy_access_df)
        assert payload["type"] == "FeatureCollection"
        assert isinstance(payload["features"], list)

    def test_feature_count_matches_tracts(self, toy_tracts_gdf, toy_access_df):
        payload = build_tract_payload(toy_tracts_gdf, toy_access_df)
        assert len(payload["features"]) == 2

    def test_required_fields_present(self, toy_tracts_gdf, toy_access_df):
        required = {
            "tract_id", "walking_classification", "straight_line_classification",
            "walking_dist_miles", "straight_line_dist_miles", "disagrees",
            "is_urban", "is_low_income", "population", "diabetes_pct",
            "nearest_store_name",
        }
        payload = build_tract_payload(toy_tracts_gdf, toy_access_df)
        for feat in payload["features"]:
            missing = required - set(feat["properties"].keys())
            assert not missing, f"Missing keys: {missing}"

    def test_geometry_present(self, toy_tracts_gdf, toy_access_df):
        payload = build_tract_payload(toy_tracts_gdf, toy_access_df)
        for feat in payload["features"]:
            assert feat["geometry"]["type"] in ("Polygon", "MultiPolygon")

    def test_no_nan_in_json(self, toy_tracts_gdf, toy_access_df,
                            toy_tracts_meta, toy_health_df):
        payload = build_tract_payload(
            toy_tracts_gdf, toy_access_df,
            tracts_meta=toy_tracts_meta, health_df=toy_health_df,
        )
        # json.dumps raises ValueError if NaN is present (strict=False default
        # in Python actually encodes NaN as 'NaN' which is invalid JSON).
        # We use allow_nan=False to catch any slip-through.
        serialized = json.dumps(payload, allow_nan=False)  # raises if NaN present
        assert "NaN" not in serialized
        assert "Infinity" not in serialized

    def test_nan_distance_becomes_null(self, toy_tracts_gdf):
        access = pd.DataFrame([
            {
                "tract_id": "47093000100",
                "walking_classification": "unknown",
                "straight_line_classification": "unknown",
                "walking_dist_miles": float("nan"),
                "straight_line_dist_miles": float("inf"),
                "disagrees": False,
            },
            {
                "tract_id": "47093000200",
                "walking_classification": "adequate_access",
                "straight_line_classification": "adequate_access",
                "walking_dist_miles": 0.5,
                "straight_line_dist_miles": 0.4,
                "disagrees": False,
            },
        ])
        payload = build_tract_payload(toy_tracts_gdf, access)
        props_100 = next(f["properties"] for f in payload["features"]
                         if f["properties"]["tract_id"] == "47093000100")
        assert props_100["walking_dist_miles"] is None
        assert props_100["straight_line_dist_miles"] is None

    def test_nearest_store_names_wired(self, toy_tracts_gdf, toy_access_df):
        names = {"47093000100": "KROGER #123", "47093000200": "ALDI 70008"}
        payload = build_tract_payload(toy_tracts_gdf, toy_access_df,
                                      nearest_store_names=names)
        for feat in payload["features"]:
            gid = feat["properties"]["tract_id"]
            assert feat["properties"]["nearest_store_name"] == names[gid]

    def test_no_nearest_store_names_gives_null(self, toy_tracts_gdf, toy_access_df):
        payload = build_tract_payload(toy_tracts_gdf, toy_access_df)
        for feat in payload["features"]:
            assert feat["properties"]["nearest_store_name"] is None

    def test_demographics_merged(self, toy_tracts_gdf, toy_access_df,
                                 toy_tracts_meta, toy_health_df):
        payload = build_tract_payload(
            toy_tracts_gdf, toy_access_df,
            tracts_meta=toy_tracts_meta, health_df=toy_health_df,
        )
        props_100 = next(f["properties"] for f in payload["features"]
                         if f["properties"]["tract_id"] == "47093000100")
        assert props_100["population"] == pytest.approx(3000.0)
        assert props_100["diabetes_pct"] == pytest.approx(11.2)

    def test_disagrees_flag(self, toy_tracts_gdf, toy_access_df):
        payload = build_tract_payload(toy_tracts_gdf, toy_access_df)
        props_map = {f["properties"]["tract_id"]: f["properties"]
                     for f in payload["features"]}
        assert props_map["47093000100"]["disagrees"] is True
        assert props_map["47093000200"]["disagrees"] is False

    def test_json_serializable(self, toy_tracts_gdf, toy_access_df,
                               toy_tracts_meta, toy_health_df):
        payload = build_tract_payload(
            toy_tracts_gdf, toy_access_df,
            tracts_meta=toy_tracts_meta, health_df=toy_health_df,
        )
        # Must not raise
        json.dumps(payload)


# ---------------------------------------------------------------------------
# build_node_grid structure (mocked graph)
# ---------------------------------------------------------------------------

class TestBuildNodeGrid:
    def test_grid_structure(self):
        """build_node_grid returns expected keys and shapes."""
        from map_payload import GRID_MINLAT, GRID_MAXLAT, GRID_MINLON, GRID_MAXLON, GRID_STEP

        # Minimal mock: 3 nodes in Knox County bounds
        class _FakeGraph:
            def nodes(self, data=False):
                pts = [
                    (1, {"x": 238000.0, "y": 3977000.0}),  # rough UTM for ~36.0,-84.0
                    (2, {"x": 240000.0, "y": 3978000.0}),
                    (3, {"x": 242000.0, "y": 3976000.0}),
                ]
                if data:
                    return pts
                return [p[0] for p in pts]

        fake_g         = _FakeGraph()
        nearest_dist   = {1: 0.5, 2: 1.2, 3: float("inf")}
        nearest_store  = {1: 10, 2: 10, 3: 11}
        store_names    = {10: "KROGER", 11: "ALDI"}

        result = build_node_grid(fake_g, nearest_dist, nearest_store,
                                 store_name_by_node=store_names)

        assert "minlat" in result
        assert "minlon" in result
        assert "step"   in result
        assert "rows"   in result
        assert "cols"   in result
        assert "distances"    in result
        assert "store_indices" in result
        assert "stores"       in result

        expected_rows = math.ceil((GRID_MAXLAT - GRID_MINLAT) / GRID_STEP) + 1
        expected_cols = math.ceil((GRID_MAXLON - GRID_MINLON) / GRID_STEP) + 1
        assert result["rows"] == expected_rows
        assert result["cols"] == expected_cols
        assert len(result["distances"])    == expected_rows * expected_cols
        assert len(result["store_indices"]) == expected_rows * expected_cols

    def test_no_nan_in_grid_json(self):
        class _FakeGraph:
            def nodes(self, data=False):
                pts = [(1, {"x": 238000.0, "y": 3977000.0})]
                return pts if data else [1]

        result = build_node_grid(
            _FakeGraph(), {1: 0.5}, {1: 10},
            store_name_by_node={10: "KROGER"},
        )
        serialized = json.dumps(result, allow_nan=False)
        assert "NaN" not in serialized

    def test_inf_distance_excluded(self):
        class _FakeGraph:
            def nodes(self, data=False):
                pts = [(1, {"x": 238000.0, "y": 3977000.0})]
                return pts if data else [1]

        result = build_node_grid(
            _FakeGraph(), {1: float("inf")}, {1: 10},
        )
        # All distances should be None since the only node has inf distance
        assert all(d is None for d in result["distances"])
