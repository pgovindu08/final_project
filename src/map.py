"""
Author: Pranav Govindu

Interactive Folium map showing:
  - Food-access classification per tract (low / adequate, based on walking distance)
  - Walking-vs-straight-line disagreements (highlighted borders)
  - Diabetes-rate overlay (when health data is available)
  - Address search box with Nominatim geocoding and result card
"""

import json
from pathlib import Path

import folium

from map_payload import build_tract_payload, build_node_grid

ROOT        = Path(__file__).resolve().parents[1]
KNOX_CENTER = [35.9606, -83.9207]   # Knox County, TN approximate centre

_ACCESS_COLORS = {
    "low_access":      "#d73027",   # red
    "adequate_access": "#1a9850",   # green
}


def build_map(tracts_gdf, access_df, health_df=None, out_html=None,
              tracts_meta=None, nearest_store_names=None,
              nearest_store_coords=None,
              G_ox=None, nearest_dist=None, nearest_store=None,
              store_name_by_node=None):
    """
    Build and save a Folium choropleth map with an address search feature.

    Parameters
    ----------
    tracts_gdf          : GeoDataFrame with census tract geometries (EPSG:4326).
                          Must have a 'GEOID' column with 11-digit tract IDs.
    access_df           : DataFrame with [tract_id, walking_classification,
                          walking_dist_miles, straight_line_dist_miles, disagrees]
    health_df           : optional DataFrame with [tract_id, diabetes_pct]
    out_html            : output path; default results/map.html
    tracts_meta         : optional DataFrame [tract_id, is_urban, population,
                          is_low_income] for result card
    nearest_store_names : optional dict {tract_id: store_name}
    G_ox                : optional projected OSMnx graph for node-grid stretch goal
    nearest_dist        : optional dict {node_id: dist_miles} for node grid
    nearest_store       : optional dict {node_id: store_node_id} for node grid
    store_name_by_node  : optional dict {store_node_id: store_name} for node grid

    Returns
    -------
    folium.Map
    """
    if out_html is None:
        out_html = ROOT / "results" / "map.html"

    merged = tracts_gdf.merge(access_df, left_on="GEOID", right_on="tract_id", how="left")
    if health_df is not None:
        merged = merged.merge(health_df, left_on="GEOID", right_on="tract_id", how="left")

    m = folium.Map(location=KNOX_CENTER, zoom_start=11, tiles="CartoDB positron")

    for _, row in merged.iterrows():
        cls       = row.get("walking_classification", "")
        color     = _ACCESS_COLORS.get(cls, "#aaaaaa")
        disagrees = bool(row.get("disagrees", False))

        lines = [
            f"<b>Tract:</b> {row.get('GEOID', 'N/A')}",
            f"<b>Walking access:</b> {cls or 'N/A'}",
            f"<b>Walking dist:</b> {row.get('walking_dist_miles', float('nan')):.2f} mi",
            f"<b>Straight-line:</b> {row.get('straight_line_dist_miles', float('nan')):.2f} mi",
            f"<b>Methods disagree:</b> {'yes' if disagrees else 'no'}",
        ]
        if health_df is not None and "diabetes_pct" in row.index:
            lines.append(f"<b>Diabetes rate:</b> {row.get('diabetes_pct', float('nan')):.1f}%")

        folium.GeoJson(
            row["geometry"].__geo_interface__,
            style_function=lambda _, c=color, d=disagrees: {
                "fillColor":   c,
                "color":       "#ff7f00" if d else "#000000",
                "weight":      2 if d else 1,
                "fillOpacity": 0.55,
            },
            tooltip=folium.Tooltip("<br>".join(lines)),
        ).add_to(m)

    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_html))

    # Build JSON payloads for the search feature
    tract_payload = build_tract_payload(
        tracts_gdf, access_df,
        tracts_meta=tracts_meta,
        health_df=health_df,
        nearest_store_names=nearest_store_names,
        nearest_store_coords=nearest_store_coords,
    )

    node_grid = None
    if G_ox is not None and nearest_dist is not None and nearest_store is not None:
        try:
            node_grid = build_node_grid(
                G_ox, nearest_dist, nearest_store,
                store_name_by_node=store_name_by_node,
            )
            print(f"Node grid: {node_grid['rows']}x{node_grid['cols']} cells")
        except Exception as exc:  # noqa: BLE001
            print(f"Node grid skipped: {exc}")

    _inject_search_ui(Path(out_html), m._id, tract_payload, node_grid)
    print(f"Map saved -> {out_html}")
    return m


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _inject_search_ui(out_html_path, map_id, tract_payload, node_grid=None):
    """Post-process the saved HTML to inject the search box and result card."""
    tract_json     = json.dumps(tract_payload, separators=(",", ":"))
    node_grid_json = json.dumps(node_grid, separators=(",", ":")) if node_grid else "null"

    injection = _SEARCH_CSS + _search_html(map_id) + _search_js(map_id, tract_json, node_grid_json)

    html = out_html_path.read_text(encoding="utf-8")
    html = html.replace("</body>", injection + "\n</body>", 1)
    out_html_path.write_text(html, encoding="utf-8")


_SEARCH_CSS = """
<style>
/* FoodRoute address search -- injected by src/map.py */
#fr-root {
  position: absolute;
  top: 10px;
  right: 10px;
  z-index: 1000;
  width: 340px;
  max-width: calc(100vw - 20px);
  font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  font-size: 13px;
}
.fr-panel {
  background: #fff;
  border-radius: 10px;
  box-shadow: 0 4px 20px rgba(0,0,0,0.14), 0 1px 4px rgba(0,0,0,0.07);
  overflow: hidden;
  color: #374151;
}
/* -- brand header -- */
.fr-brand {
  background: #1b2d45;
  padding: 10px 14px 9px;
  display: flex;
  align-items: baseline;
  gap: 7px;
}
.fr-brand-icon { color: #64b590; font-size: 13px; }
.fr-brand-name {
  color: #fff;
  font-size: 15px;
  font-weight: 700;
  letter-spacing: -0.01em;
}
.fr-brand-sub {
  color: #7fa8c8;
  font-size: 11px;
  margin-left: auto;
  white-space: nowrap;
}
/* -- search area -- */
.fr-search-body { padding: 10px 12px 8px; }
.fr-searchrow {
  display: flex;
  gap: 5px;
  align-items: center;
}
#fr-input {
  flex: 1;
  padding: 7px 10px;
  border: 1.5px solid #d1d5db;
  border-radius: 6px;
  font-size: 13px;
  outline: none;
  font-family: inherit;
  min-width: 0;
  background: #f9fafb;
  color: #111827;
  transition: border-color 0.15s, background 0.15s;
}
#fr-input:focus { border-color: #2e7d52; background: #fff; }
#fr-input::placeholder { color: #9ca3af; }
.fr-btn-search {
  padding: 7px 11px;
  background: #2e7d52;
  color: #fff;
  border: none;
  border-radius: 6px;
  cursor: pointer;
  font-size: 13px;
  font-family: inherit;
  font-weight: 600;
  white-space: nowrap;
  transition: background 0.15s;
}
.fr-btn-search:hover { background: #265f41; }
.fr-btn-clear {
  padding: 6px 9px;
  background: none;
  color: #9ca3af;
  border: 1.5px solid #d1d5db;
  border-radius: 6px;
  cursor: pointer;
  font-size: 15px;
  line-height: 1;
  transition: color 0.15s, border-color 0.15s;
}
.fr-btn-clear:hover { color: #374151; border-color: #9ca3af; }
#fr-status {
  min-height: 14px;
  margin-top: 5px;
  font-size: 11.5px;
  line-height: 1.35;
  color: #6b7280;
}
.fr-status-err { color: #b83c27 !important; }
.fr-footer-note {
  font-size: 10.5px;
  color: #b0bec5;
  margin-top: 4px;
}
/* -- result card -- */
#fr-card {
  margin-top: 6px;
  position: relative;
  max-height: 60vh;
  overflow-y: auto;
}
.fr-card-inner { padding: 12px 14px 12px; }
.fr-close {
  position: absolute;
  top: 8px;
  right: 10px;
  background: none;
  border: none;
  font-size: 17px;
  cursor: pointer;
  color: #9ca3af;
  line-height: 1;
  padding: 2px 4px;
  transition: color 0.15s;
}
.fr-close:hover { color: #374151; }
/* classification badge */
.fr-badge {
  border-radius: 6px;
  padding: 8px 10px 7px;
  margin-bottom: 10px;
  margin-right: 22px;
  line-height: 1.3;
}
.fr-badge-label {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: rgba(255,255,255,0.8);
}
.fr-badge-desc {
  font-size: 13px;
  font-weight: 600;
  color: #fff;
  margin-top: 2px;
}
/* section headers */
.fr-sect {
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: #9ca3af;
  margin: 10px 0 5px;
  padding-bottom: 4px;
  border-bottom: 1px solid #e9e8e4;
}
.fr-sect:first-of-type { margin-top: 0; }
/* data rows */
.fr-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
  margin: 4px 0;
  line-height: 1.45;
}
.fr-label { color: #6b7280; flex-shrink: 0; font-size: 12px; }
.fr-val { font-weight: 500; color: #111827; text-align: right; font-size: 12.5px; }
.fr-val-mono {
  font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
  font-size: 11.5px;
  color: #374151;
}
/* callouts */
.fr-warn {
  font-size: 11.5px;
  color: #92400e;
  background: #fffbeb;
  border-left: 3px solid #f59e0b;
  padding: 5px 7px;
  margin: 6px 0;
  border-radius: 0 4px 4px 0;
  line-height: 1.4;
}
.fr-addr-row {
  margin-top: 6px;
  padding: 6px 8px;
  background: #f0fdf4;
  border-left: 3px solid #2e7d52;
  border-radius: 0 4px 4px 0;
  font-size: 11.5px;
  line-height: 1.45;
  color: #166534;
}
.fr-note {
  font-size: 10.5px;
  color: #9ca3af;
  margin: 8px 0 0;
  line-height: 1.4;
}
@media (max-width: 480px) {
  #fr-root { width: calc(100vw - 20px); right: 10px; }
  #fr-card { max-height: 55vh; }
}
</style>
"""


def _search_html(map_id):
    return f"""
<div id="fr-root" data-mapid="map_{map_id}">
  <div class="fr-panel" id="fr-searchpanel">
    <div class="fr-brand">
      <span class="fr-brand-icon"><i class="fas fa-route"></i></span>
      <span class="fr-brand-name">FoodRoute</span>
      <span class="fr-brand-sub">Knox County &middot; TN</span>
    </div>
    <div class="fr-search-body">
      <div class="fr-searchrow">
        <input id="fr-input" type="text"
               placeholder="Search a Knox County address"
               autocomplete="off" spellcheck="false" />
        <button class="fr-btn-search" onclick="FR.search()" aria-label="Search">
          <i class="fas fa-search"></i>
        </button>
        <button class="fr-btn-clear" onclick="FR.clear()" title="Clear" aria-label="Clear">&times;</button>
      </div>
      <div id="fr-status"></div>
      <div class="fr-footer-note">Geocoded via OpenStreetMap &middot; Nominatim</div>
    </div>
  </div>
</div>
"""


def _search_js(map_id, tract_json, node_grid_json):
    return f"""
<script>
/* FoodRoute address search -- injected by src/map.py */
const FR_TRACT_DATA = {tract_json};
const FR_NODE_GRID  = {node_grid_json};

(function () {{
  'use strict';

  /* ---- config ---------------------------------------------------------- */
  const NOMINATIM   = 'https://nominatim.openstreetmap.org/search';
  const KNOX_VBOX   = '-84.45,36.22,-83.52,35.80';
  const KNOX_MINLAT = 35.80, KNOX_MAXLAT = 36.22;
  const KNOX_MINLON = -84.45, KNOX_MAXLON = -83.52;
  const LOW_COLOR   = '#b83c27';
  const OK_COLOR    = '#2e7d52';
  const MAP_VAR     = document.getElementById('fr-root').dataset.mapid;

  /* ---- state ----------------------------------------------------------- */
  let searchMarker   = null;
  let highlightLayer = null;
  let storeMarker    = null;

  function leafletMap() {{
    return window[MAP_VAR];
  }}

  /* ---- point-in-polygon (ray casting) ---------------------------------- */
  function pipRing(lat, lng, ring) {{
    let inside = false;
    const n = ring.length;
    for (let i = 0, j = n - 1; i < n; j = i++) {{
      /* ring[k] = [longitude, latitude] per GeoJSON convention */
      const xi = ring[i][0], yi = ring[i][1];
      const xj = ring[j][0], yj = ring[j][1];
      if ((yi > lat) !== (yj > lat)) {{
        const xCross = xi + (lat - yi) / (yj - yi) * (xj - xi);
        if (lng < xCross) inside = !inside;
      }}
    }}
    return inside;
  }}

  function pipPolygon(lat, lng, rings) {{
    if (!pipRing(lat, lng, rings[0])) return false;
    for (let h = 1; h < rings.length; h++) {{
      if (pipRing(lat, lng, rings[h])) return false;
    }}
    return true;
  }}

  function pointInGeometry(lat, lng, geom) {{
    if (geom.type === 'Polygon') {{
      return pipPolygon(lat, lng, geom.coordinates);
    }}
    if (geom.type === 'MultiPolygon') {{
      return geom.coordinates.some(poly => pipPolygon(lat, lng, poly));
    }}
    return false;
  }}

  function findTract(lat, lng) {{
    for (const f of FR_TRACT_DATA.features) {{
      if (pointInGeometry(lat, lng, f.geometry)) return f;
    }}
    return null;
  }}

  /* ---- node grid lookup (stretch goal) --------------------------------- */
  function getAddressDist(lat, lng) {{
    if (!FR_NODE_GRID) return null;
    const g = FR_NODE_GRID;
    const r = Math.round((lat - g.minlat) / g.step);
    const c = Math.round((lng - g.minlon) / g.step);
    if (r < 0 || r >= g.rows || c < 0 || c >= g.cols) return null;
    const idx  = r * g.cols + c;
    const dist = g.distances[idx];
    const si   = g.store_indices[idx];
    if (dist === null || dist === undefined) return null;
    return {{
      dist: dist,
      name: (si !== null && si !== undefined) ? g.stores[si] : null,
    }};
  }}

  /* ---- geocoding ------------------------------------------------------- */
  async function geocode(rawQuery) {{
    let q = rawQuery.trim();
    const hasCtx = /knox|knoxville|tennessee|\\bTN\\b/i.test(q);
    if (!hasCtx) q += ', Knox County, Tennessee';
    const params = new URLSearchParams({{
      q: q, format: 'json', limit: '1',
      viewbox: KNOX_VBOX, bounded: '1', countrycodes: 'us',
      'accept-language': 'en',
    }});
    let resp;
    try {{
      resp = await fetch(NOMINATIM + '?' + params, {{
        headers: {{ 'Accept-Language': 'en', 'User-Agent': 'FoodRoute student project' }},
      }});
    }} catch (_) {{
      throw new Error('geocoder_unavailable');
    }}
    if (!resp.ok) throw new Error('geocoder_unavailable');
    const data = await resp.json();
    if (!data.length) throw new Error('not_found');
    const lat = parseFloat(data[0].lat);
    const lng = parseFloat(data[0].lon);
    if (lat < KNOX_MINLAT || lat > KNOX_MAXLAT ||
        lng < KNOX_MINLON || lng > KNOX_MAXLON) {{
      throw new Error('outside_knox');
    }}
    return {{ lat, lng }};
  }}

  /* ---- UI helpers ------------------------------------------------------ */
  function setStatus(msg, isErr) {{
    const el = document.getElementById('fr-status');
    el.textContent = msg;
    el.className   = isErr ? 'fr-status-err' : '';
  }}

  function fmt(val, digits, suffix) {{
    return (typeof val === 'number') ? val.toFixed(digits) + suffix : 'N/A';
  }}

  function buildCard(lat, lng, feature) {{
    const p  = feature.properties;
    const isLow      = p.walking_classification === 'low_access';
    const badgeClr   = isLow ? LOW_COLOR : OK_COLOR;
    const badgeLbl   = isLow ? 'Low Access' : 'Adequate Access';
    const badgeDesc  = isLow
      ? 'Food desert by USDA walking measure'
      : 'Within acceptable walking distance';
    const urban      = p.is_urban ? 'Urban' : 'Rural';
    let cutoff;
    if (p.is_urban) {{
      cutoff = p.is_low_income ? '0.5 mi (low-income urban)' : '1 mi (urban)';
    }} else {{
      cutoff = p.is_low_income ? '10 mi (low-income rural)' : '20 mi (rural)';
    }}
    const pop       = (typeof p.population === 'number')
                        ? Math.round(p.population).toLocaleString() : 'N/A';
    const slCls     = p.straight_line_classification === 'low_access'
                        ? 'Low access' : 'Adequate';
    const storeName = p.nearest_store_name || 'N/A';

    const slNote = p.disagrees
      ? `<div class="fr-warn">&#9888;&nbsp; Straight-line method classifies this tract as
          <b>${{p.straight_line_classification === 'low_access' ? 'low access' : 'adequate'}}</b>,
          but actual walking routes show <b>${{isLow ? 'low access' : 'adequate'}}</b>.</div>`
      : '';

    const diabBlock = (typeof p.diabetes_pct === 'number')
      ? `<p class="fr-sect">Health &mdash; CDC PLACES</p>
         <div class="fr-row">
           <span class="fr-label">Diabetes rate</span>
           <span class="fr-val">${{p.diabetes_pct.toFixed(1)}}%</span>
         </div>
         <p class="fr-note">Model estimate for this census tract. Correlation only &mdash; not a direct cause.</p>`
      : '';

    const addrDist = getAddressDist(lat, lng);
    const addrBlock = addrDist
      ? `<div class="fr-addr-row">
           <b>From this address (approx):</b> ${{addrDist.dist.toFixed(2)}} mi
           ${{addrDist.name ? '&middot; ' + addrDist.name : ''}}
         </div>`
      : '';

    return `<div id="fr-card" class="fr-panel">
  <button class="fr-close" onclick="FR.closeCard()" aria-label="Close">&times;</button>
  <div class="fr-card-inner">
    <div class="fr-badge" style="background:${{badgeClr}}">
      <div class="fr-badge-label">${{badgeLbl}}</div>
      <div class="fr-badge-desc">${{badgeDesc}}</div>
    </div>
    <p class="fr-sect">Tract</p>
    <div class="fr-row">
      <span class="fr-label">Census tract</span>
      <span class="fr-val fr-val-mono">${{p.tract_id}}</span>
    </div>
    <div class="fr-row">
      <span class="fr-label">Type</span>
      <span class="fr-val">${{urban}}</span>
    </div>
    <div class="fr-row">
      <span class="fr-label">Population</span>
      <span class="fr-val">${{pop}}</span>
    </div>
    <p class="fr-sect">Walking Route</p>
    <div class="fr-row">
      <span class="fr-label">Distance (tract center)</span>
      <span class="fr-val">${{fmt(p.walking_dist_miles,2,' mi')}}</span>
    </div>
    <div class="fr-row">
      <span class="fr-label">USDA cutoff</span>
      <span class="fr-val">${{cutoff}}</span>
    </div>
    <div class="fr-row">
      <span class="fr-label">Nearest SNAP store</span>
      <span class="fr-val">${{storeName}}</span>
    </div>
    ${{addrBlock}}
    <p class="fr-sect">Straight-Line Comparison</p>
    <div class="fr-row">
      <span class="fr-label">Distance</span>
      <span class="fr-val">${{fmt(p.straight_line_dist_miles,2,' mi')}}</span>
    </div>
    <div class="fr-row">
      <span class="fr-label">Classification</span>
      <span class="fr-val">${{slCls}}</span>
    </div>
    ${{slNote}}
    ${{diabBlock}}
    <p class="fr-note">Classification covers the census tract as a whole, based on its population-weighted center &mdash; not this exact address.</p>
  </div>
</div>`;
  }}

  /* ---- main actions ---------------------------------------------------- */
  function clearSearch() {{
    const lm = leafletMap();
    if (lm) {{
      if (searchMarker)   {{ lm.removeLayer(searchMarker);   searchMarker   = null; }}
      if (highlightLayer) {{ lm.removeLayer(highlightLayer); highlightLayer = null; }}
      if (storeMarker)    {{ lm.removeLayer(storeMarker);    storeMarker    = null; }}
      lm.flyTo([35.9606, -83.9207], 11);
    }}
    const card = document.getElementById('fr-card');
    if (card) card.remove();
    document.getElementById('fr-input').value = '';
    setStatus('', false);
  }}

  function closeCard() {{
    const lm = leafletMap();
    if (lm) {{
      if (highlightLayer) {{ lm.removeLayer(highlightLayer); highlightLayer = null; }}
      if (searchMarker)   {{ lm.removeLayer(searchMarker);   searchMarker   = null; }}
      if (storeMarker)    {{ lm.removeLayer(storeMarker);    storeMarker    = null; }}
    }}
    const card = document.getElementById('fr-card');
    if (card) card.remove();
  }}

  async function runSearch() {{
    const q = document.getElementById('fr-input').value.trim();
    if (!q) return;

    setStatus('Searching...', false);
    closeCard();

    let lat, lng;

    /* lat,lon direct entry */
    const llMatch = q.match(/^(-?\\d+\\.?\\d*)\\s*,\\s*(-?\\d+\\.?\\d*)$/);
    if (llMatch) {{
      lat = parseFloat(llMatch[1]);
      lng = parseFloat(llMatch[2]);
    }} else {{
      try {{
        const r = await geocode(q);
        lat = r.lat; lng = r.lng;
      }} catch (err) {{
        if (err.message === 'not_found') {{
          setStatus('Address not found. Try adding more detail, or enter coordinates as "lat, lon".', true);
        }} else if (err.message === 'outside_knox') {{
          setStatus('That location appears to be outside Knox County, TN.', true);
        }} else {{
          setStatus('Geocoder unavailable. Enter coordinates as "lat, lon" to continue.', true);
        }}
        return;
      }}
    }}

    if (lat < KNOX_MINLAT || lat > KNOX_MAXLAT ||
        lng < KNOX_MINLON || lng > KNOX_MAXLON) {{
      setStatus('That location is outside Knox County, TN.', true);
      return;
    }}

    const lm = leafletMap();
    if (lm) {{
      if (searchMarker) lm.removeLayer(searchMarker);
      searchMarker = L.marker([lat, lng]).addTo(lm);
      lm.flyTo([lat, lng], 14);
    }}

    const feature = findTract(lat, lng);
    if (!feature) {{
      setStatus(
        'This address is outside our study area (Knox County subset), so we have no result for it.',
        true
      );
      return;
    }}

    if (lm) {{
      if (highlightLayer) lm.removeLayer(highlightLayer);
      highlightLayer = L.geoJSON(feature.geometry, {{
        style: {{ color: '#ffd700', weight: 4, fillOpacity: 0, interactive: false }},
      }}).addTo(lm);

      /* Store marker */
      if (storeMarker) lm.removeLayer(storeMarker);
      const p = feature.properties;
      if (typeof p.nearest_store_lat === 'number' &&
          typeof p.nearest_store_lon === 'number') {{
        storeMarker = L.circleMarker(
          [p.nearest_store_lat, p.nearest_store_lon],
          {{ radius: 9, fillColor: '#2e7d52', color: '#fff', weight: 2, fillOpacity: 0.95 }}
        ).addTo(lm);
        storeMarker.bindTooltip(
          '<b>Nearest store</b><br>' + (p.nearest_store_name || 'SNAP supermarket'),
          {{ permanent: false }}
        );
      }}
    }}

    setStatus('', false);
    const root = document.getElementById('fr-root');
    root.insertAdjacentHTML('beforeend', buildCard(lat, lng, feature));
  }}

  /* ---- expose public API and internal test hooks ----------------------- */
  window.FR            = {{ search: runSearch, clear: clearSearch, closeCard: closeCard }};
  window._FR_findTract = findTract;
  window._FR_buildCard = buildCard;

  document.addEventListener('DOMContentLoaded', function () {{
    const inp = document.getElementById('fr-input');
    if (inp) inp.addEventListener('keydown', function (e) {{
      if (e.key === 'Enter') runSearch();
    }});
  }});

}})();
</script>
"""
