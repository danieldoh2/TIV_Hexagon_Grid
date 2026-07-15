"""
tiv_hex_map.py
================
Builds an interactive Leaflet/folium map with toggleable hexagon-grid overlays
that flag geographic clusters of Total Insured Value (TIV) exceeding a
threshold.

------------------------------------------------------------------------
KEY ASSUMPTIONS (read before using)
------------------------------------------------------------------------
1. "Radius" = hexagon CIRCUMRADIUS (center -> vertex distance), in miles.
2. Hexagons are POINTY-TOP and tessellate with no gaps/overlaps (a true
   hex-grid, not "circles of that radius" - a hex grid is the natural way
   to tile a plane with hexagons; every point is assigned to exactly ONE
   hexagon of a given grid, and TIV is summed over all policies that fall
   in that hexagon).
3. Distances are computed in a projected, equal-area CRS (EPSG:5070,
   Conus Albers) so "1 mile" is an actual mile, not a lon/lat degree
   approximation.
4. Threshold comparison: total_tiv > threshold  -> RED (exceeded)
                          total_tiv <= threshold -> GREEN
5. Only hexagons that actually contain at least one policy are drawn
   (there's no reason to render empty ocean/desert hexagons), so the grid
   effectively "spans the USA" wherever your data does.
6. The map background is blank/white (no street tiles) so only the
   hexagons (and, optionally, the raw policy points) are visible.

------------------------------------------------------------------------
QUICK START
------------------------------------------------------------------------
    import pandas as pd
    from tiv_hex_map import generate_tiv_map

    df = pd.read_csv("policies.csv")   # needs longitude, latitude, TIV columns

    m, flagged_dfs, hex_data = generate_tiv_map(df, load_defaults=True)

    # Get the policies that landed in a "red" (exceeded) hexagon for Grid 1:
    grid1_flagged = flagged_dfs["Grid 1 (1.0 mi radius, $75,000,000 threshold)"]

    # Add a brand new grid later without touching the defaults:
    m, flagged_dfs, hex_data = generate_tiv_map(
        df,
        load_defaults=True,
        custom_grids=[{"radius_miles": 3, "threshold": 150_000_000, "name": "My New Grid"}],
    )
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
import folium
from folium import FeatureGroup, LayerControl

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
MILES_TO_METERS = 1609.344

# Conus Albers Equal Area - good general-purpose projected CRS for the
# continental US (distances/areas in meters are accurate). If your data
# includes AK/HI/PR you may want to swap this for a more appropriate CRS.
PROJECTED_CRS = "EPSG:5070"
GEOGRAPHIC_CRS = "EPSG:4326"


# --------------------------------------------------------------------------
# Hex-grid math (pointy-top axial hex grid)
# Reference: https://www.redblobgames.com/grids/hexagons/
# --------------------------------------------------------------------------
def _points_to_axial(x, y, R):
    """Vectorized: project (x, y) meters -> nearest axial hex (q, r) for a
    pointy-top hex grid with circumradius R (meters)."""
    q = (np.sqrt(3) / 3 * x - 1 / 3 * y) / R
    r = (2 / 3 * y) / R
    return _axial_round(q, r)


def _axial_round(q, r):
    """Vectorized cube-coordinate rounding to snap fractional axial coords
    to the nearest valid hex."""
    x = q
    z = r
    y = -x - z

    rx = np.round(x)
    ry = np.round(y)
    rz = np.round(z)

    x_diff = np.abs(rx - x)
    y_diff = np.abs(ry - y)
    z_diff = np.abs(rz - z)

    cond1 = (x_diff > y_diff) & (x_diff > z_diff)
    cond2 = (~cond1) & (y_diff > z_diff)

    rx_final = np.where(cond1, -ry - rz, rx)
    rz_final = np.where(cond1, rz, np.where(cond2, -rx - ry, rz))

    return rx_final.astype(np.int64), rz_final.astype(np.int64)


def _axial_to_pixel(q, r, R):
    """Axial (q, r) -> pixel/meter center (x, y) for a pointy-top hex grid."""
    x = R * np.sqrt(3) * (q + r / 2.0)
    y = R * 1.5 * r
    return x, y


def _hexagon_polygon(cx, cy, R):
    """Build a pointy-top hexagon Polygon centered at (cx, cy) with
    circumradius R (meters)."""
    angles = np.deg2rad(np.arange(0, 360, 60) - 30)  # pointy-top vertices
    xs = cx + R * np.cos(angles)
    ys = cy + R * np.sin(angles)
    return Polygon(zip(xs, ys))


# --------------------------------------------------------------------------
# Core aggregation
# --------------------------------------------------------------------------
def _assign_hexagons(df, radius_miles, lon_col, lat_col):
    """Project policies and snap each one to a hex cell (q, r) for the given
    hex radius. Returns a GeoDataFrame (in the projected CRS) with hex_q,
    hex_r, hex_id columns added."""
    R = radius_miles * MILES_TO_METERS

    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs=GEOGRAPHIC_CRS,
    ).to_crs(PROJECTED_CRS)

    xs = gdf.geometry.x.to_numpy()
    ys = gdf.geometry.y.to_numpy()

    qs, rs = _points_to_axial(xs, ys, R)

    gdf["hex_q"] = qs
    gdf["hex_r"] = rs
    gdf["hex_id"] = [f"{q}_{r}" for q, r in zip(qs, rs)]

    return gdf


def _build_hex_layer(df, radius_miles, threshold, lon_col, lat_col, tiv_col, grid_short):
    """Returns:
        hex_gdf   - one row per occupied hexagon (geometry in lon/lat),
                     with total_tiv, policy_count, color ('red'/'green'),
                     hex_uid (unique join key), and centroid lat/lon.
        point_gdf - original policies with hex_id / hex_uid attached
                     (projected CRS) - this is the join key back to the map.
    """
    R = radius_miles * MILES_TO_METERS

    point_gdf = _assign_hexagons(df, radius_miles, lon_col, lat_col)
    point_gdf["hex_uid"] = grid_short + "_" + point_gdf["hex_id"]

    agg = (
        point_gdf.groupby(["hex_id", "hex_uid"])
        .agg(
            total_tiv=(tiv_col, "sum"),
            policy_count=(tiv_col, "size"),
            hex_q=("hex_q", "first"),
            hex_r=("hex_r", "first"),
        )
        .reset_index()
    )

    centers = [_axial_to_pixel(q, r, R) for q, r in zip(agg["hex_q"], agg["hex_r"])]
    polygons = [_hexagon_polygon(cx, cy, R) for cx, cy in centers]

    hex_gdf = gpd.GeoDataFrame(agg, geometry=polygons, crs=PROJECTED_CRS)
    hex_gdf["color"] = np.where(hex_gdf["total_tiv"] > threshold, "red", "green")

    # Centroid lat/lon as an additional, human-readable way to cross-check
    # a hexagon on the map against a row in the exported data. Computed
    # while still in the projected (meters) CRS for accuracy, then carried
    # along through the reprojection to lon/lat.
    centroids_proj = hex_gdf.geometry.centroid.to_crs(GEOGRAPHIC_CRS)
    hex_gdf = hex_gdf.to_crs(GEOGRAPHIC_CRS)
    hex_gdf["centroid_lat"] = centroids_proj.y.to_numpy()
    hex_gdf["centroid_lon"] = centroids_proj.x.to_numpy()

    return hex_gdf, point_gdf


# --------------------------------------------------------------------------
# Map building
# --------------------------------------------------------------------------
def _add_hex_feature_groups(m, hex_gdf, grid_label):
    """Adds two FeatureGroups to the map for one grid:
       - all hexagons (green + red), shown by default
       - red-only hexagons ("exceeded" toggle), hidden by default

    Each hexagon shows its unique Hex ID (hex_uid) on hover (tooltip) AND
    on click (popup, stays open so you can read/copy it). That same
    hex_uid is the join key present in the exported flagged CSV/DataFrame,
    so you can click a suspicious red hexagon on the map and filter the
    data for exactly that hexagon.
    """
    all_fg = FeatureGroup(name=grid_label, show=True)
    red_fg = FeatureGroup(name=f"{grid_label} \u2014 Exceeded Only", show=False)

    for _, row in hex_gdf.iterrows():
        info_html = (
            f"<b>Hex ID:</b> {row['hex_uid']}<br>"
            f"<b>Grid:</b> {grid_label}<br>"
            f"<b>Total TIV:</b> ${row['total_tiv']:,.0f}<br>"
            f"<b>Policy Count:</b> {int(row['policy_count'])}<br>"
            f"<b>Status:</b> {'EXCEEDED' if row['color'] == 'red' else 'OK'}"
        )
        style = {
            "fillColor": row["color"],
            "color": row["color"],
            "weight": 1,
            "fillOpacity": 0.5,
        }

        folium.GeoJson(
            row["geometry"].__geo_interface__,
            style_function=lambda _feat, style=style: style,
            tooltip=folium.Tooltip(info_html),
            popup=folium.Popup(info_html, max_width=300),
        ).add_to(all_fg)

        if row["color"] == "red":
            folium.GeoJson(
                row["geometry"].__geo_interface__,
                style_function=lambda _feat, style=style: style,
                tooltip=folium.Tooltip(info_html),
                popup=folium.Popup(info_html, max_width=300),
            ).add_to(red_fg)

    all_fg.add_to(m)
    red_fg.add_to(m)


def _add_points_layer(m, df, lon_col, lat_col, tiv_col):
    """Optional raw policy-location layer (off by default) so individual
    POIs can be inspected on top of the hex grids."""
    pts_fg = FeatureGroup(name="Policy Locations (POIs)", show=False)
    for _, row in df.iterrows():
        folium.CircleMarker(
            location=[row[lat_col], row[lon_col]],
            radius=2,
            color="#333333",
            fill=True,
            fill_opacity=0.8,
            weight=0,
            tooltip=f"TIV: ${row[tiv_col]:,.0f}",
        ).add_to(pts_fg)
    pts_fg.add_to(m)


def _make_light_map(center_lat, center_lon, basemap="cartodbpositron"):
    """A folium map on a light/white-styled street basemap (CartoDB Positron
    by default) so roads, state lines, and place labels are visible under
    the hexagons without a busy/colorful map competing with the overlay."""
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=5,
        tiles=basemap,
        control_scale=True,
    )
    return m


def export_flagged_dataframes(flagged_dfs, output_dir="."):
    """
    Convenience helper: writes one CSV per grid to `output_dir`, containing
    the policies that fell inside a threshold-exceeding ("red") hexagon for
    that grid.

    Parameters
    ----------
    flagged_dfs : dict[str, pandas.DataFrame]
        The second return value from generate_tiv_map().
    output_dir : str
        Folder to write the CSVs into (created if it doesn't exist).

    Returns
    -------
    dict[str, str]
        Mapping of grid name -> CSV file path written.
    """
    import os
    import re

    os.makedirs(output_dir, exist_ok=True)
    paths = {}
    for name, fdf in flagged_dfs.items():
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
        path = os.path.join(output_dir, f"flagged_{safe_name}.csv")
        fdf.to_csv(path, index=False)
        paths[name] = path
        print(f"  Wrote {len(fdf)} flagged policies -> {path}")
    return paths


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------
def generate_tiv_map(
    df,
    load_defaults=True,
    custom_grids=None,
    lon_col="longitude",
    lat_col="latitude",
    tiv_col="TIV",
    show_points_layer=True,
    basemap="cartodbpositron",
    output_html="tiv_hex_map.html",
):
    """
    Build an interactive white-background map with toggleable hexagon-grid
    TIV-concentration overlays.

    Parameters
    ----------
    df : pandas.DataFrame
        Must contain numeric TIV, longitude, and latitude columns (names
        configurable via tiv_col / lon_col / lat_col).
    load_defaults : bool
        If True, loads the three standard grids:
            Grid 1: 1.0 mi radius,  $75,000,000 threshold
            Grid 2: 2.5 mi radius, $100,000,000 threshold
            Grid 3: 5.0 mi radius, $250,000,000 threshold
        If False, only custom_grids (if any) are built.
    custom_grids : list[dict] or None
        Each dict needs:
            "radius_miles": float
            "threshold":    float
            "name":         str (optional - auto-generated if omitted)
        Example: [{"radius_miles": 3, "threshold": 150_000_000}]
    lon_col, lat_col, tiv_col : str
        Column names in df.
    show_points_layer : bool
        Adds an (off-by-default) toggleable layer of raw policy locations.
    basemap : str
        Folium tile name for the base layer. Default "cartodbpositron" is a
        clean, near-white OpenStreetMap-based style (roads/labels visible,
        no busy colors). Use "cartodbdark_matter" for a dark theme, or any
        other folium-supported tile name/URL if you want a different look.
    output_html : str
        Path to save the standalone interactive HTML map.

    Returns
    -------
    m : folium.Map
        The interactive map object (also saved to output_html).
    flagged_dfs : dict[str, pandas.DataFrame]
        Keyed by grid name. Each value is the subset of `df` whose policies
        fell inside a RED (threshold-exceeding) hexagon for that grid.
    hex_layer_data : dict[str, geopandas.GeoDataFrame]
        Keyed by grid name. Each value is the full hexagon-level
        aggregation (total_tiv, policy_count, color, geometry) for that
        grid, in case you want to inspect/export it directly.
    """
    if tiv_col not in df.columns or lon_col not in df.columns or lat_col not in df.columns:
        raise ValueError(
            f"df must contain columns: '{tiv_col}', '{lon_col}', '{lat_col}'"
        )

    grids = []
    if load_defaults:
        grids.append({"radius_miles": 1.0, "threshold": 75_000_000, "name": None})
        grids.append({"radius_miles": 2.5, "threshold": 100_000_000, "name": None})
        grids.append({"radius_miles": 5.0, "threshold": 250_000_000, "name": None})

    if custom_grids:
        grids.extend(custom_grids)

    if not grids:
        raise ValueError(
            "No grids to build. Set load_defaults=True and/or pass custom_grids."
        )

    # Auto-name any grid missing a name, and assign a short code (G1, G2, ...)
    # used to build each hexagon's unique hex_uid join key.
    grid_counter = 1
    for g in grids:
        g["short_code"] = f"G{grid_counter}"
        if not g.get("name"):
            g["name"] = (
                f"Grid {grid_counter} "
                f"({g['radius_miles']:.1f} mi radius, "
                f"${g['threshold']:,.0f} threshold)"
            )
        grid_counter += 1

    center_lat = df[lat_col].mean()
    center_lon = df[lon_col].mean()
    m = _make_light_map(center_lat, center_lon, basemap=basemap)

    if show_points_layer:
        _add_points_layer(m, df, lon_col, lat_col, tiv_col)

    flagged_dfs = {}
    hex_layer_data = {}

    for grid in grids:
        hex_gdf, point_gdf = _build_hex_layer(
            df,
            grid["radius_miles"],
            grid["threshold"],
            lon_col,
            lat_col,
            tiv_col,
            grid["short_code"],
        )

        _add_hex_feature_groups(m, hex_gdf, grid["name"])

        red_hex = hex_gdf.loc[hex_gdf["color"] == "red", ["hex_id", "hex_uid", "total_tiv"]]
        flagged = point_gdf[point_gdf["hex_id"].isin(red_hex["hex_id"])].merge(
            red_hex.rename(columns={"total_tiv": "hex_total_tiv"}),
            on=["hex_id", "hex_uid"],
            how="left",
        )
        flagged["grid_name"] = grid["name"]
        flagged["grid_threshold"] = grid["threshold"]

        # hex_uid is the join key back to the map (same value shown in each
        # hexagon's tooltip/popup) - put it, and the flagged context, first.
        lead_cols = ["hex_uid", "grid_name", "hex_total_tiv", "grid_threshold"]
        other_cols = [c for c in flagged.columns if c not in lead_cols + ["geometry", "hex_q", "hex_r", "hex_id"]]
        flagged = flagged[lead_cols + other_cols].reset_index(drop=True)

        flagged_dfs[grid["name"]] = flagged
        hex_layer_data[grid["name"]] = hex_gdf

    LayerControl(collapsed=False).add_to(m)
    m.save(output_html)
    print(f"Map saved to: {output_html}")
    for name, fdf in flagged_dfs.items():
        print(f"  {name}: {len(fdf)} policies flagged in exceeded hexagons")

    return m, flagged_dfs, hex_layer_data


    # m, flagged_dfs, hex_layer_data = generate_tiv_map(
    #     sample_df, load_defaults=True, output_html="/home/claude/tiv_hex_map_demo.html"
    # )

    # Demonstrate adding a future custom grid on top of the defaults
    # m2, flagged_dfs2, hex_layer_data2 = generate_tiv_map(
    #     sample_df,
    #     load_defaults=True,
    #     custom_grids=[{"radius_miles": 3, "threshold": 150_000_000, "name": "Grid 4 (3 mi, $150M)"}],
    #     output_html="/home/claude/tiv_hex_map_demo_with_custom.html",
    # )

    # # Demonstrate exporting each grid's "red hexagon" policies to its own CSV
    # export_flagged_dataframes(flagged_dfs2, output_dir="/home/claude/flagged_exports")

    # Each grid's flagged rows are also directly usable as DataFrames without
    # ever touching a CSV, e.g.:
    #   grid1_df = flagged_dfs2["Grid 1 (1.0 mi radius, $75,000,000 threshold)"]
    #   grid2_df = flagged_dfs2["Grid 2 (2.5 mi radius, $100,000,000 threshold)"]
    #   grid3_df = flagged_dfs2["Grid 3 (5.0 mi radius, $250,000,000 threshold)"]
    #   grid4_df = flagged_dfs2["Grid 4 (3 mi, $150M)"]
