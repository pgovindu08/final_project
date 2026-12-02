# FoodRoute — Walking-Distance Food Access Analyzer

**Knox County, TN**
Pranav Govindu · Srinath Narayanan · Tejas Srinivasan
COSC 303/308 — University of Tennessee, Knoxville

---

## What It Does

FoodRoute answers one question: **how far does a Knox County resident have to walk to reach a SNAP-authorized grocery store?**

It downloads the real OpenStreetMap walking network, runs multi-source Dijkstra from every SNAP store simultaneously, and classifies each of the 121 census tracts in Knox County as low-access or adequate using USDA food-desert thresholds. The result is an interactive map you open in a browser — no server required.

Key outputs:
- Walking distance from every street intersection to the nearest SNAP store
- Census tract classification (low-access / adequate) using USDA cutoffs
- Side-by-side comparison with straight-line (crow-flies) distances
- Optional correlation with CDC PLACES diabetes rates by tract
- In-browser address search: type any Knox County address and get an instant result card

---

## Requirements

- Python 3.10 or later
- Internet connection on first run (data is cached afterward)
- Optional: a free Census API key for real income/poverty demographics

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/pgovindu08/final_project.git
cd final_project

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

### Standard run (uses cached data if available)

```bash
python run_pipeline.py
```

This will:
1. Load the Knox County walking network from OpenStreetMap (~92,000 nodes)
2. Load SNAP-authorized retailer locations from the USDA
3. Build the adjacency-list graph and k-d tree
4. Snap all store locations to the nearest graph node
5. Run multi-source Dijkstra to compute walking distances
6. Load census tract geometries and demographic data
7. Classify all 121 tracts using USDA thresholds
8. Build and open `results/map.html` in your browser

### Force re-download all source data

```bash
python run_pipeline.py --refresh
```

Use this if the SNAP retailer list or street network may have changed.

### Skip the map (data check only)

```bash
python run_pipeline.py --no-map
```

Runs everything through Dijkstra and prints statistics without building the HTML file. Useful for quick validation.

---

## Optional: Census API Key

Without a key, all tracts default to `is_low_income = False`. With a key, the pipeline fetches real poverty-rate data from the Census Bureau and applies the correct USDA income thresholds (0.5 mi for low-income urban tracts instead of 1 mi).

```bash
export CENSUS_API_KEY=your_key_here   # macOS / Linux
set CENSUS_API_KEY=your_key_here      # Windows
python run_pipeline.py
```

Get a free key at https://api.census.gov/data/key_signup.html

---

## Running the Tests

```bash
python -m pytest tests/ -v
```

All 58 tests pass without a network connection. The test suite covers:
- Heap correctness (BinaryHeap and IndexedHeap)
- Dijkstra single-source, repeated, and multi-source variants
- K-d tree nearest-neighbor queries
- Map payload builder (`_safe`, `build_tract_payload`, `build_node_grid`)

---

## Using the Map

Open `results/map.html` in any modern browser by double-clicking it. No web server is needed.

### Map layers

| Color | Meaning |
|-------|---------|
| Red / orange | Low-access tract — tract center is farther from a SNAP store than the USDA threshold |
| Blue / teal | Adequate-access tract |
| Hatched outline | Tract where the walking and straight-line methods disagree |

Click any tract to see its walking distance, straight-line distance, nearest store, and (if available) diabetes rate.

### Address search

The **FoodRoute** panel in the top-right corner lets you search any Knox County address.

1. Type a street address (e.g. `400 W Summit Hill Dr, Knoxville`) and press Enter or click the search icon.
2. A pin drops at the address, the containing tract is highlighted in gold, and a result card appears showing the tract's classification and nearest store.
3. A green circle marks the nearest SNAP store on the map.
4. Click **×** in the result card or the clear button to reset.

You can also enter coordinates directly — type `lat, lon` (e.g. `36.0014, -83.9185`) to bypass the geocoder entirely.

The search uses OpenStreetMap's Nominatim geocoder. Results are restricted to Knox County bounds.

---

## Running the Benchmarks

```bash
python benchmark.py
```

Compares lazy-deletion Dijkstra vs. indexed-heap Dijkstra and k-d tree query time across synthetic graphs of increasing size. Results are written to CSV files and plots are saved as PNG images.

---

## Project Structure

```
final_project/
├── run_pipeline.py          # End-to-end pipeline entry point
├── benchmark.py             # Standalone benchmark harness
├── requirements.txt
├── README.md
├── USER_MANUAL.txt
├── DEMO_GUIDE.txt
├── FINAL_REPORT.txt
├── src/
│   ├── data_loading.py      # OSMnx walk network + USDA SNAP store download
│   ├── graph.py             # Adjacency-list graph; weights in miles
│   ├── heaps.py             # BinaryHeap (lazy) and IndexedHeap (decrease-key)
│   ├── dijkstra.py          # Single-source, repeated, and multi-source Dijkstra
│   ├── kdtree.py            # 2-D k-d tree; O(log n) nearest-neighbor
│   ├── snapping.py          # Snap lat/lon points to nearest graph node
│   ├── classification.py    # USDA low-access thresholds per tract
│   ├── map.py               # Folium map builder + address search UI injection
│   ├── map_payload.py       # JSON payloads embedded in the map HTML
│   ├── health.py            # CDC PLACES diabetes data + Spearman correlation
│   └── benchmarks.py        # Timing experiments for Dijkstra and k-d tree
├── tests/
│   ├── test_dijkstra.py
│   ├── test_kdtree.py
│   ├── test_map_payload.py
│   └── test_map_ui.py       # Playwright UI tests (skipped without Chromium)
├── data/
│   ├── raw/                 # Downloaded source files (git-ignored)
│   └── processed/           # Cached GeoPackage files (git-ignored)
└── results/
    └── map.html             # Generated interactive map (git-ignored)
```

---

## USDA Classification Thresholds

| Tract type | Low-access threshold |
|------------|---------------------|
| Urban | more than 1 mile to nearest store |
| Low-income urban | more than 0.5 miles |
| Rural | more than 20 miles |
| Low-income rural | more than 10 miles |

A tract is marked low-income if its Census poverty rate is 20% or higher. Urban/rural is determined by population density (500 people per square mile threshold).

---

## Algorithm Overview

**Multi-source Dijkstra** — the central algorithm
All SNAP store nodes are seeded into the priority queue at distance 0. A single Dijkstra pass then relaxes outward, labeling every reachable intersection with its nearest store and walking distance. Complexity: O((V + E) log V) — independent of the number of stores.

**K-d tree** — used for two snapping operations
1. Snapping store lat/lon coordinates to the nearest graph node before Dijkstra
2. Snapping census tract centroids to the nearest graph node to read off their walking distance

**Ray-casting point-in-polygon** — used in the browser address search
The JavaScript client receives all 121 tract polygons as an embedded GeoJSON blob and uses a ray-casting algorithm to find which tract contains a searched address. Handles Polygon and MultiPolygon geometries with holes.

---

## Troubleshooting

**"No module named osmnx"**
Make sure you activated the virtual environment before running: `source .venv/bin/activate`

**Pipeline hangs on "Downloading walk network"**
OSMnx queries the OpenStreetMap Overpass API, which can be slow or rate-limited. Wait a few minutes and retry, or run `python run_pipeline.py --refresh` after the network comes back.

**Map search says "Geocoder unavailable"**
The Nominatim geocoder requires an internet connection. As a fallback, enter coordinates directly in `lat, lon` format (e.g. `35.964, -83.920`).

**All tracts show "1 mile (urban)" cutoff**
No Census API key is set. Set `CENSUS_API_KEY` in your environment to load real income data.

**Zero SNAP stores found**
The USDA SNAP retailer file format changes occasionally. Run `python run_pipeline.py --refresh` to re-download the latest file.
