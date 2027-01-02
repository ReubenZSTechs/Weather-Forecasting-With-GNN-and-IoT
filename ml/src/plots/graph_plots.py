"""Charts of the graph: the cities, the edges between them, and how the model uses them."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patheffects import withStroke

from ml.src.config import CONFIG
from ml.src.plots.style import BLUE, GREY, LIGHT_BLUE, ORANGE, draw_heatmap, save_figure

MAP_LINE_KM = 600                                         # the map only draws edges up to this distance
ZOOM_AREA = {"xlim": (105.0, 108.9), "ylim": (-7.3, -5.2)}   # western Java, where many cities lie close together

# Names are written to the upper right of the dot, except where they would cover another city
NAME_POSITION = {"xytext": (6, 5), "ha": "left"}
LEFT_ABOVE = {"xytext": (-6, 5), "ha": "right"}
LEFT_BELOW = {"xytext": (-6, -13), "ha": "right"}
RIGHT_BELOW = {"xytext": (6, -13), "ha": "left"}
OTHER_NAME_POSITIONS = {"Karawaci": LEFT_BELOW, "Palembang": LEFT_ABOVE, "Bengkulu": LEFT_BELOW,
                        "Yogyakarta": LEFT_BELOW, "Surabaya": RIGHT_BELOW, "Denpasar": RIGHT_BELOW}


def cities_in_zoom_area(city_names: list[str]) -> list[str]:
    (west, east), (south, north) = ZOOM_AREA["xlim"], ZOOM_AREA["ylim"]
    inside = []
    for city in city_names:
        latitude, longitude = CONFIG["CITIES"][city]
        if west < longitude < east and south < latitude < north:
            inside.append(city)
    return inside


def draw_city_map(axes: plt.Axes, closeness: pd.DataFrame, distance_km: pd.DataFrame, city_names: list[str],
                  named_cities: list[str]):
    """Cities as dots and edges as lines. The thicker the line, the closer the cities."""
    # 1. Edges
    for number, first in enumerate(city_names):
        for second in city_names[:number]:
            if distance_km.loc[first, second] <= MAP_LINE_KM:
                (lat_1, lon_1), (lat_2, lon_2) = CONFIG["CITIES"][first], CONFIG["CITIES"][second]
                axes.plot([lon_1, lon_2], [lat_1, lat_2], color=LIGHT_BLUE, zorder=1,
                          linewidth=0.3 + 3 * closeness.loc[first, second] ** 2)

    # 2. Cities and their names
    for city in city_names:
        latitude, longitude = CONFIG["CITIES"][city]
        is_target = city == CONFIG["TARGET_CITY"]
        axes.scatter(longitude, latitude, s=90 if is_target else 50, color=ORANGE if is_target else BLUE,
                     edgecolor="white", linewidth=1.5, zorder=3)
        if city in named_cities:
            name = axes.annotate(city, (longitude, latitude), textcoords="offset points", zorder=2,
                                 **OTHER_NAME_POSITIONS.get(city, NAME_POSITION))
            name.set_path_effects([withStroke(linewidth=3, foreground="white")])      # readable on top of lines

    axes.margins(0.04, 0.12)      # room for the names at the border
    axes.set(xlabel="longitude", ylabel="latitude", aspect="equal")


def plot_city_map(closeness: pd.DataFrame, distance_km: pd.DataFrame, folder: Path):
    """All cities above, and a closer look at western Java below."""
    all_cities = list(closeness.index)
    zoom_cities = cities_in_zoom_area(all_cities)
    far_cities = [city for city in all_cities if city not in zoom_cities]

    figure, (big, small) = plt.subplots(2, 1, figsize=(12, 11), height_ratios=[1, 1.5])
    draw_city_map(big, closeness, distance_km, all_cities, named_cities=far_cities)
    big.add_patch(plt.Rectangle((ZOOM_AREA["xlim"][0], ZOOM_AREA["ylim"][0]),
                                np.ptp(ZOOM_AREA["xlim"]), np.ptp(ZOOM_AREA["ylim"]), fill=False, edgecolor=GREY))
    big.set_title(f"The graph: every city is connected to every other city (lines drawn up to {MAP_LINE_KM} km)")

    draw_city_map(small, closeness, distance_km, zoom_cities, named_cities=zoom_cities)
    small.set(title="Closer look at the box: thicker line = closer together", **ZOOM_AREA)
    save_figure(figure, folder / "city_map.png")


def plot_closeness_heatmap(closeness: pd.DataFrame, folder: Path):
    """Edge feature 1: exp(-distance / 300 km)."""
    closeness = closeness.mask(np.eye(len(closeness), dtype=bool))      # a city sends nothing to itself
    figure, axes = plt.subplots(figsize=(10, 8.5))
    draw_heatmap(axes, closeness, title="Edge feature 1: how close are two cities?",
                 label="closeness (1 = same place, 0 = very far)", limit=1)
    axes.set(xlabel="from", ylabel="to")
    save_figure(figure, folder / "edge_closeness.png")


def plot_wind_heatmaps(wind_by_month: dict[str, pd.DataFrame], folder: Path):
    """Edge feature 2: does the wind blow from one city towards the other? It changes with the monsoon."""
    figure, grid = plt.subplots(1, len(wind_by_month), figsize=(19, 8.5), sharey=True)
    limit = max(table.abs().max().max() for table in wind_by_month.values())
    for axes, (month, table) in zip(grid, wind_by_month.items()):
        draw_heatmap(axes, table, title=f"Edge feature 2, average wind in {month}",
                     label="blue = blows from there to here, red = against", diverging=True, limit=limit)
        axes.set(xlabel="from", ylabel="to")
    save_figure(figure, folder / "edge_wind.png")


def plot_edge_distributions(distance_km: pd.DataFrame, wind: np.ndarray, near_km: int, folder: Path):
    """How long are the edges, how much wind do they carry, and how many near neighbours has a city?"""
    pairs = np.triu_indices(len(distance_km), k=1)
    near_neighbours = ((distance_km <= near_km).sum(axis=1) - 1).sort_values()      # - 1: not the city itself

    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(16, 5.5))
    left.hist(distance_km.to_numpy()[pairs], bins=25, color=BLUE, edgecolor="white")
    left.set(title=f"Distance of the {len(pairs[0])} city pairs", xlabel="km", ylabel="pairs")

    middle.hist(wind, bins=60, color=BLUE, edgecolor="white", linewidth=0.3)
    middle.set(title="Wind along the edges, all hours", xlabel="edge feature 2 (+ = towards the city)", yticks=[])

    right.barh(near_neighbours.index, near_neighbours, height=0.65, color=BLUE)
    right.set(title=f"Near neighbours (within {near_km} km)", xlabel="cities")
    right.grid(axis="y", visible=False)
    right.tick_params(axis="y", labelsize=8.5)
    save_figure(figure, folder / "graph_distributions.png")


def plot_attention_heatmap(attention: pd.DataFrame, folder: Path):
    """How much every city listens to every other city, averaged over the test period."""
    figure, axes = plt.subplots(figsize=(11, 8.5))
    draw_heatmap(axes, 100 * attention, title="Attention: who listens to whom?", label="% of the attention")
    axes.set(xlabel="from ('nobody' = ignores all cities)", ylabel="to")
    save_figure(figure, folder / "attention.png")


def plot_influence(influence: pd.DataFrame, name_column: str, title: str, file_name: str, folder: Path):
    """How much worse does the forecast get without one city, or without one variable?"""
    table = influence.sort_values("error_increase_%")
    figure, axes = plt.subplots(figsize=(8, 1.5 + 0.27 * len(table)))
    axes.barh(table[name_column], table["error_increase_%"], height=0.65, color=BLUE)
    axes.axvline(0, color=GREY, linewidth=1)
    axes.set(title=title, xlabel="increase of the error in %, when it gets values from another moment")
    axes.grid(axis="y", visible=False)
    save_figure(figure, folder / file_name)
