# GIS Spatial Analysis: Water Catchment & Disease Hotspot Mapping (Kisumu Basin)

An automated geospatial analytics and interactive Web GIS pipeline evaluating household water/clinic accessibility, 1,000-meter service catchment buffers, and spatial disease clusters across six sub-counties in the Kisumu Basin, Kenya.

**[View Live Interactive GIS Map (GitHub Pages)](https://github.io)**

## Business & Public Health Objective
Public health planners and NGOs need spatial visibility into where rural and peri-urban households fall outside safe water-point service catchments and whether waterborne illness clusters geographically. This workflow transforms raw GPS survey coordinates into metric proximity models, statistical hotspot maps, and an interactive Leaflet.js dashboard.

## Geospatial Architecture & Methodology
1. **Coordinate Reference System (CRS) Reprojection:** Converts WGS84 (`EPSG:4326`) GPS coordinates into projected metric **UTM Zone 36S (`EPSG:32736`)** using `GeoPandas` for accurate distance and area geoprocessing.
2. **Catchment Buffering & Spatial Joins:** Generates **1,000m Euclidean service buffers** around functional solar boreholes, protected springs, and piped water kiosks, classifying 300 surveyed households into served (`≤1km`) vs. underserved (`>1km`) zones.
3. **Getis-Ord Gi\* Spatial Autocorrelation:** Computes local spatial hotspot Z-scores across a 1,200m neighborhood bandwidth to isolate statistically significant (`95% CI`) 14-day diarrhea clusters.
4. **Interactive Web GIS & GeoJSON Export:** Outputs standard `data/kisumu_wash_spatial_audit.geojson` layers and renders a multi-layer `Folium` / Leaflet.js web map (`index.html`) deployed via GitHub Pages.
## Tools, Libraries & GIS Standards
- **Geospatial & GIS Processing:** Python (`GeoPandas`, `Shapely`), Coordinate Reference System (CRS) Reprojection (`WGS84 / EPSG:4326` to `UTM Zone 36S / EPSG:32736`), Euclidean Catchment Buffering (`1,000m`), Spatial Joins, and Getis-Ord Gi* Spatial Autocorrelation.
- **Interactive Web Mapping & Visualization:** `Folium` (`Leaflet.js`), `HeatMap` & `MarkerCluster` Plugins, `Matplotlib` Statistical Audit Charts, and `GeoJSON` (`RFC 7946`) Spatial Data Exports.
- **Automation & Deployment:** `GitHub Actions` CI/CD Automated Build Pipeline and `GitHub Pages` Static Web GIS Hosting.


## Repository Structure
- `src/generate_wash_gis_map.py` — End-to-end GeoPandas & Folium geoprocessing script.
- `data/kisumu_wash_spatial_audit.geojson` — Projected spatial audit dataset with distance & Gi\* attributes.
- `index.html` — Live interactive web map with toggleable catchment buffers, hotspot heatmap, and facility markers.
- `.github/workflows/build_gis_map.yml` — Automated CI/CD pipeline building all spatial outputs on push.
