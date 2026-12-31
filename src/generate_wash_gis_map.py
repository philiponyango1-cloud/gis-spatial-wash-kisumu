import os
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium.plugins import MarkerCluster, HeatMap
import matplotlib.pyplot as plt

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
np.random.seed(42)

# 1. Define Kisumu Sub-County Zones (WGS84 / EPSG:4326)
zones = [
    {"sub_county": "Nyalenda A & B", "lat": -0.1180, "lon": 34.7640},
    {"sub_county": "Manyatta",       "lat": -0.0950, "lon": 34.7820},
    {"sub_county": "Kondele",        "lat": -0.0820, "lon": 34.7690},
    {"sub_county": "Kolwa East",     "lat": -0.1050, "lon": 34.8350},
    {"sub_county": "Kajulu",         "lat": -0.0550, "lon": 34.8120},
    {"sub_county": "Kisumu West",    "lat": -0.0780, "lon": 34.7050},
]

# 2. Generate Clean Water Points (Boreholes & Protected Kiosks)
water_rows = []
for i in range(18):
    z = zones[i % len(zones)]
    water_rows.append({
        "facility_id": f"WP-{i+1:02d}",
        "facility_type": np.random.choice(["Solar Borehole", "Protected Spring", "Piped Water Kiosk"], p=[0.4, 0.25, 0.35]),
        "status": np.random.choice(["Functional", "Needs Repair"], p=[0.83, 0.17]),
        "sub_county": z["sub_county"],
        "lat": z["lat"] + np.random.normal(0, 0.008),
        "lon": z["lon"] + np.random.normal(0, 0.008),
    })
df_water = pd.DataFrame(water_rows)
gdf_water = gpd.GeoDataFrame(
    df_water, geometry=gpd.points_from_xy(df_water["lon"], df_water["lat"]), crs="EPSG:4326"
)

# 3. Generate Health Clinics
clinic_rows = []
for i in range(8):
    z = zones[i % len(zones)]
    clinic_rows.append({
        "clinic_id": f"HC-{i+1:02d}",
        "clinic_name": f"{z['sub_county']} Health Centre {i+1}",
        "sub_county": z["sub_county"],
        "lat": z["lat"] + np.random.normal(0, 0.011),
        "lon": z["lon"] + np.random.normal(0, 0.011),
    })
df_clinics = pd.DataFrame(clinic_rows)
gdf_clinics = gpd.GeoDataFrame(
    df_clinics, geometry=gpd.points_from_xy(df_clinics["lon"], df_clinics["lat"]), crs="EPSG:4326"
)

# 4. Generate 300 Surveyed Households
hh_rows = []
for i in range(300):
    z = zones[np.random.choice(len(zones), p=[0.22, 0.20, 0.18, 0.15, 0.13, 0.12])]
    hh_rows.append({
        "hh_id": f"HH-{i+1:03d}",
        "sub_county": z["sub_county"],
        "treated_water": np.random.choice([1, 0], p=[0.62, 0.38]),
        "soap_available": np.random.choice([1, 0], p=[0.58, 0.42]),
        "lat": z["lat"] + np.random.normal(0, 0.014),
        "lon": z["lon"] + np.random.normal(0, 0.014),
    })
df_hh = pd.DataFrame(hh_rows)
gdf_hh = gpd.GeoDataFrame(
    df_hh, geometry=gpd.points_from_xy(df_hh["lon"], df_hh["lat"]), crs="EPSG:4326"
)

# 5. Reproject to UTM Zone 36S (EPSG:32736) for Metric Geoprocessing
water_utm = gdf_water[gdf_water["status"] == "Functional"].to_crs("EPSG:32736")
clinics_utm = gdf_clinics.to_crs("EPSG:32736")
hh_utm = gdf_hh.to_crs("EPSG:32736")

hh_utm["dist_water_m"] = hh_utm.geometry.apply(lambda g: water_utm.distance(g).min()).round(1)
hh_utm["dist_clinic_m"] = hh_utm.geometry.apply(lambda g: clinics_utm.distance(g).min()).round(1)
hh_utm["within_1km_water"] = np.where(hh_utm["dist_water_m"] <= 1000, "Inside 1km Buffer", "Underserved (>1km)")

# Simulate 14-Day Diarrhea Incidence Driven by Spatial Distance & Hygiene
risk_logit = (
    -2.2
    + 0.0012 * hh_utm["dist_water_m"]
    + 1.05 * (1 - hh_utm["treated_water"])
    + 0.85 * (1 - hh_utm["soap_available"])
)
prob = 1 / (1 + np.exp(-risk_logit))
hh_utm["diarrhea_14d"] = np.random.binomial(1, prob)

# Local Spatial Autocorrelation (Getis-Ord Gi* Z-score within 1,200m bandwidth)
global_mean = hh_utm["diarrhea_14d"].mean()
global_std = hh_utm["diarrhea_14d"].std()

def compute_gi_star(row):
    neighbors = hh_utm[hh_utm.geometry.distance(row.geometry) <= 1200]
    n_k = len(neighbors)
    if n_k <= 1 or global_std == 0:
        return 0.0
    local_sum = neighbors["diarrhea_14d"].sum()
    z_score = (local_sum - global_mean * n_k) / (
        global_std * np.sqrt((len(hh_utm) * n_k - n_k**2) / (len(hh_utm) - 1))
    )
    return round(float(z_score), 2)

hh_utm["gi_star_z"] = [compute_gi_star(r) for _, r in hh_utm.iterrows()]
hh_utm["hotspot_class"] = np.select(
    [hh_utm["gi_star_z"] >= 1.96, hh_utm["gi_star_z"] <= -1.96],
    ["Hotspot (95% CI)", "Coldspot (95% CI)"],
    default="Not Significant"
)

# 6. Export GeoJSON & Build Interactive Leaflet/Folium Web Map
gdf_hh_final = hh_utm.to_crs("EPSG:4326")
gdf_hh_final.to_file("data/kisumu_wash_spatial_audit.geojson", driver="GeoJSON")

m = folium.Map(location=[-0.0950, 34.7750], zoom_start=12, tiles="CartoDB positron")

buffer_layer = folium.FeatureGroup(name="1,000m Water Catchment Buffers (UTM 36S)", show=True)
water_buffers = water_utm.copy()
water_buffers["geometry"] = water_buffers.geometry.buffer(1000)
for _, row in water_buffers.to_crs("EPSG:4326").iterrows():
    folium.GeoJson(
        row["geometry"],
        style_function=lambda x: {"fillColor": "#0ea5e9", "color": "#0284c7", "weight": 1.5, "fillOpacity": 0.14},
        tooltip=f"{row['facility_id']} ({row['facility_type']}) — 1km Service Buffer"
    ).add_to(buffer_layer)
buffer_layer.add_to(m)

heat_layer = folium.FeatureGroup(name="14-Day Diarrhea Hotspot Density (Gi*)", show=True)
heat_data = [[r.lat, r.lon, r.diarrhea_14d] for _, r in gdf_hh_final.iterrows() if r.diarrhea_14d == 1]
HeatMap(heat_data, radius=18, blur=14, min_opacity=0.35).add_to(heat_layer)
heat_layer.add_to(m)

hh_cluster = MarkerCluster(name="Surveyed Households (n=300)", show=False).add_to(m)
for _, r in gdf_hh_final.iterrows():
    color = "#dc2626" if r["diarrhea_14d"] == 1 else "#16a34a"
    folium.CircleMarker(
        location=[r["lat"], r["lon"]],
        radius=5,
        color=color,
        fill=True,
        fill_opacity=0.85,
        popup=(
            f"<b>{r['hh_id']} ({r['sub_county']})</b><br>"
            f"Distance to Water: <b>{r['dist_water_m']} m</b> ({r['within_1km_water']})<br>"
            f"Distance to Clinic: <b>{r['dist_clinic_m']} m</b><br>"
            f"Gi* Z-Score: <b>{r['gi_star_z']}</b> ({r['hotspot_class']})<br>"
            f"14-Day Diarrhea Case: <b>{'Yes' if r['diarrhea_14d']==1 else 'No'}</b>"
        ),
    ).add_to(hh_cluster)

fac_layer = folium.FeatureGroup(name="Water Points & Health Clinics", show=True)
for _, r in gdf_water.iterrows():
    folium.Marker(
        location=[r["lat"], r["lon"]],
        icon=folium.Icon(color="blue" if r["status"] == "Functional" else "orange", icon="tint", prefix="fa"),
        popup=f"<b>{r['facility_id']}</b>: {r['facility_type']} ({r['status']})"
    ).add_to(fac_layer)

for _, r in gdf_clinics.iterrows():
    folium.Marker(
        location=[r["lat"], r["lon"]],
        icon=folium.Icon(color="red", icon="plus-square", prefix="fa"),
        popup=f"<b>{r['clinic_id']}</b>: {r['clinic_name']}"
    ).add_to(fac_layer)
fac_layer.add_to(m)

summary_html = f"""
<div style="position: fixed; bottom: 24px; left: 24px; z-index: 9999; background: white; padding: 14px 18px;
            border-radius: 8px; box-shadow: 0 2px 12px rgba(0,0,0,0.18); font-family: Arial, sans-serif; width: 295px;">
  <h4 style="margin: 0 0 6px 0; color: #0f172a; font-size: 14px;">Kisumu WASH &amp; GIS Accessibility Audit</h4>
  <p style="margin: 0 0 8px 0; font-size: 11px; color: #475569;">CRS: WGS84 (EPSG:4326) &amp; UTM 36S (EPSG:32736)</p>
  <div style="font-size: 12px; line-height: 1.5; color: #1e293b;">
    • <b>Households Audited:</b> {len(gdf_hh_final)} (6 Sub-Counties)<br>
    • <b>Underserved (&gt;1km Buffer):</b> {(gdf_hh_final['dist_water_m'] > 1000).mean()*100:.1f}%<br>
    • <b>Mean Distance to Water:</b> {gdf_hh_final['dist_water_m'].mean():.0f} m<br>
    • <b>Diarrhea Rate (&gt;1km vs &le;1km):</b>
      {gdf_hh_final[gdf_hh_final['dist_water_m']>1000]['diarrhea_14d'].mean()*100:.1f}% vs.
      {gdf_hh_final[gdf_hh_final['dist_water_m']<=1000]['diarrhea_14d'].mean()*100:.1f}%
  </div>
</div>
"""
m.get_root().html.add_child(folium.Element(summary_html))
folium.LayerControl(collapsed=False).add_to(m)
m.save("index.html")

# 7. Generate Static 2-Panel GIS Audit Chart for Upwork & README
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

sub_summary = (
    gdf_hh_final.groupby("sub_county")
    .agg(mean_dist=("dist_water_m", "mean"), diarrhea_pct=("diarrhea_14d", lambda s: s.mean() * 100))
    .sort_values("mean_dist", ascending=True)
)
axes[0].barh(sub_summary.index, sub_summary["mean_dist"], color="#0284c7", edgecolor="#0f172a", height=0.6)
axes[0].axvline(1000, color="#dc2626", linestyle="--", linewidth=1.5, label="1,000m Catchment Threshold")
axes[0].set_title("Mean Euclidean Distance to Functional Water (m)", fontweight="bold", fontsize=11)
axes[0].set_xlabel("Distance (Meters — UTM Zone 36S)")
axes[0].legend(loc="lower right", fontsize=9)
axes[0].grid(axis="x", alpha=0.3)

buf_summary = (
    gdf_hh_final.groupby("within_1km_water")["diarrhea_14d"]
    .mean()
    .mul(100)
    .reindex(["Inside 1km Buffer", "Underserved (>1km)"])
)
bars = axes[1].bar(buf_summary.index, buf_summary.values, color=["#16a34a", "#dc2626"], width=0.5, edgecolor="#0f172a")
axes[1].set_title("14-Day Household Diarrhea Incidence by Catchment Zone", fontweight="bold", fontsize=11)
axes[1].set_ylabel("14-Day Diarrhea Incidence (%)")
axes[1].set_ylim(0, max(buf_summary.values) * 1.25)
axes[1].grid(axis="y", alpha=0.3)
for bar in bars:
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontweight="bold", fontsize=10)

plt.suptitle("Kisumu Basin Spatial WASH & Epidemiological Accessibility Summary (n = 300)", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig("outputs/kisumu_gis_spatial_summary.png", bbox_inches="tight")
plt.close()
print("Built index.html, GeoJSON, and kisumu_gis_spatial_summary.png successfully.")

