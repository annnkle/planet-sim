"""Rotatable globe with two toggleable modes:

  Simulation  -- the physics model in sim/model.py, driven by the irradiance slider
  Real Data   -- Berkeley Earth's actual Earth temperature, driven by the year + layer controls

Flip between them with the Mode buttons in the panel. A flat-map equivalent is planned separately.
"""

import numpy as np
import pygame

from sim.model import DAYS_PER_MONTH, MONTH_NAMES, SECONDS_PER_DAY, calendar, setup_world, step
from reference_data.climate_data import BerkeleyEarthTemperature
from planet_sim.grid import Grid
from planet_sim.globe_viewer import GlobeViewer
from planet_sim.units import SYMBOL, UNITS, format_temp, legend_ticks

FPS = 30
# One tick (one frame) = one month of sim time, run as several sub-steps of step(). The sub-step
# is limited by the day cycle (the sun has to move in small jumps), and by stability: with explicit
# integration land needs dt * 4*sigma*T^3 / C < 2, i.e. dt under ~0.8 day at 288 K.
# DAYS_PER_MONTH (from the model's calendar) is whole days, so every frame ends at the same time
# of day and the snapshot doesn't strobe.
SUBSTEPS_PER_DAY = 4  # 6 h sub-steps: the sun moves 90 deg of longitude per sub-step
SUBSTEPS_PER_TICK = DAYS_PER_MONTH * SUBSTEPS_PER_DAY
DT = SECONDS_PER_DAY / SUBSTEPS_PER_DAY  # seconds per sub-step
MONTH = 7  # July snapshot; the dataset is monthly, real-data mode just fixes one month for now

EARTH_TILT_DEG = 23.44  # globe lean shown in Real Data mode

SIM_STYLE = ("inferno", 220.0, 310.0)
# Fixed (not auto-scaled) so layers/years stay comparable, and anomaly is zero-centered on the
# diverging colormap's white midpoint -- the whole point of an anomaly map.
REAL_DATA_STYLE = {
    "nominal": ("coolwarm", -60.0, 40.0),
    "baseline": ("coolwarm", -60.0, 40.0),
    "anomaly": ("coolwarm", -8.0, 8.0),
}


def advance_month(grid, terrain, state) -> None:
    """Run one tick (one month) of sub-steps and store state["temperature_day_mean"]: each tile's
    temperature averaged over the month's last day, one sample after each of that day's sub-steps
    (evenly spaced, 6 h apart). A single end-of-month snapshot is always the same UTC time, which
    freezes half the planet at night; the day mean shows every tile on equal terms."""
    day_sum = grid.new_field()
    first_of_last_day = SUBSTEPS_PER_TICK - SUBSTEPS_PER_DAY
    for k in range(SUBSTEPS_PER_TICK):
        step(grid, terrain, state, DT)
        if k >= first_of_last_day:
            day_sum += state["temperature"]
    state["temperature_day_mean"] = day_sum / SUBSTEPS_PER_DAY
    state.tick += 1  # one tick = one month


def run_controls(keys: list, play_button, step_button, playing: bool) -> tuple:
    """Apply this frame's pause/play and step input. Returns (playing, months to run this frame).

    Space or the Play/Pause button toggles; Right arrow or the Step button advances one month each
    and pauses, so you stop on the month you stepped to. Every click and key press counts, even
    several in one frame."""
    toggles = keys.count(pygame.K_SPACE)
    while play_button.take_click():
        toggles += 1
    steps = keys.count(pygame.K_RIGHT)
    while step_button.take_click():
        steps += 1
    if toggles % 2:
        playing = not playing
    if steps:
        playing = False
    play_button.text = "Pause" if playing else "Play"
    return playing, (steps if steps else int(playing))


def field_units(sim_mode: bool, layer: str) -> tuple:
    """(native unit, is a difference) of the field on the globe: the sim works in K; the Berkeley
    Earth layers are in C, and the anomaly layer is a difference from the baseline."""
    if sim_mode:
        return "K", False
    return "C", layer == "anomaly"


def legend_for(sim_mode: bool, layer: str, unit: str, vmin: float, vmax: float) -> dict:
    """Title and ticks for the globe's color legend, labelled in the display unit."""
    native, diff = field_units(sim_mode, layer)
    name = "Day-mean temp" if sim_mode else {"nominal": "Temperature", "baseline": "1951-80 mean", "anomaly": "Anomaly"}[layer]
    return {"title": f"{name} ({SYMBOL[unit]})", "ticks": legend_ticks(vmin, vmax, native, unit, diff)}


def tile_info(grid, terrain, state, cell, sim_mode, field, layer, unit="K") -> list:
    """Panel lines describing the clicked tile. Type is static terrain; temperature is whatever
    the globe is showing -- the sim's day-mean temperature (plus the instantaneous value at the end
    of the month), or the selected Berkeley Earth layer -- converted to the display unit."""
    native, diff = field_units(sim_mode, layer)
    i, j = cell
    lat_lo, lat_hi, lon_lo, lon_hi = grid.cell_bounds(i, j)
    lines = [
        f"Tile (row {i}, col {j})",
        f"Lat {(lat_lo + lat_hi) / 2:+.1f}, lon {(lon_lo + lon_hi) / 2:+.1f}",
        f"Type: {'land' if terrain.land_mask[i, j] else 'water'}",
    ]
    if sim_mode:
        c = state.cell(i, j, terrain)
        if "temperature_day_mean" in state.fields:
            lines.append(f"Temp (day mean): {format_temp(c.temperature_day_mean, native, unit)}")
        lines.append(f"Temp (12:00 UTC): {format_temp(c.temperature, native, unit)}")
    else:
        value = field[i, j]
        label = "Temperature" if layer == "nominal" else f"Temp {layer}"
        lines.append(f"{label}: no data" if np.isnan(value) else f"{label}: {format_temp(value, native, unit, diff)}")
    return lines


def main():
    grid = Grid(width=180, height=90)
    terrain, state = setup_world(grid)
    be = BerkeleyEarthTemperature()

    viewer = GlobeViewer(
        grid, cmap=SIM_STYLE[0], vmin=SIM_STYLE[1], vmax=SIM_STYLE[2], land_mask=terrain.land_mask, panel_width=220
    )
    mode_group = viewer.add_button_group(
        "mode", options=["simulation", "real_data"], active="simulation", label="Mode"
    )
    unit_group = viewer.add_button_group("units", options=list(UNITS), active="K", label="Units", horizontal=True)
    play_button, step_button = viewer.add_button_row(
        "Run  (Space / Right arrow)", [("play", "Play"), ("step", "Step +1 month")]
    )
    irradiance_slider = viewer.add_slider(
        "irradiance", min_val=800.0, max_val=1800.0, value=state.params["irradiance"], label="Solar irradiance (W/m^2)"
    )
    tilt_slider = viewer.add_slider(
        "axial_tilt", min_val=0.0, max_val=180.0, value=state.params["axial_tilt_deg"], label="Axial tilt (deg)"
    )
    year_slider = viewer.add_slider("year", min_val=be.year_min, max_val=be.year_max, value=be.year_max, label="Year")
    layer_group = viewer.add_button_group(
        "layer", options=["nominal", "anomaly", "baseline"], active="nominal", label="Layer"
    )

    shown_style = None  # (mode,) or (mode, layer) -- forces a set_cmap on the first frame / on change
    loaded_data = None  # (year, layer) cache key for the real-data field
    cached_field = None
    playing = False  # starts paused: press Play/Space to run, or Step/Right to advance one month

    running = True
    while running:
        actions = viewer.poll_events()
        if actions["quit"]:
            running = False
            continue

        sim_mode = mode_group.active == "simulation"
        irradiance_slider.visible = sim_mode
        tilt_slider.visible = sim_mode
        play_button.visible = sim_mode
        step_button.visible = sim_mode
        year_slider.visible = not sim_mode
        layer_group.visible = not sim_mode

        if sim_mode:
            state.params["irradiance"] = irradiance_slider.value
            state.params["axial_tilt_deg"] = tilt_slider.value
            viewer.axis_tilt_deg = tilt_slider.value
            if shown_style != ("sim",):
                cmap, vmin, vmax = SIM_STYLE
                viewer.set_cmap(cmap)
                viewer.vmin, viewer.vmax = vmin, vmax
                shown_style = ("sim",)

            playing, months = run_controls(actions["keys"], play_button, step_button, playing)
            for _ in range(months):
                advance_month(grid, terrain, state)
            # Paused before the first month has run, there's no day mean yet: show the start state.
            field = state.fields.get("temperature_day_mean", state["temperature"])
        else:
            viewer.axis_tilt_deg = EARTH_TILT_DEG  # the real data is Earth's
            layer = layer_group.active
            if shown_style != ("real", layer):
                cmap, vmin, vmax = REAL_DATA_STYLE[layer]
                viewer.set_cmap(cmap)
                viewer.vmin, viewer.vmax = vmin, vmax
                shown_style = ("real", layer)

            year = int(round(year_slider.value))
            if loaded_data != (year, layer):
                cached_field = be.layers(grid, year, MONTH)[layer]
                loaded_data = (year, layer)
            field = cached_field

        unit = unit_group.active
        hud_lines = []
        if viewer.selected_cell is not None:
            hud_lines += tile_info(grid, terrain, state, viewer.selected_cell, sim_mode, field, layer_group.active, unit)
        if sim_mode:
            year, month, day = calendar(state)
            hud_lines.append(f"Year {year}, {MONTH_NAMES[month]} {day}" + ("" if playing else "  (paused)"))
            hud_lines.append(f"Sun over lat {state.params['subsolar_lat']:+.1f}")
        legend = legend_for(sim_mode, layer_group.active, unit, viewer.vmin, viewer.vmax)
        viewer.draw(field, hud_text="\n".join(hud_lines) or None, legend=legend)
        viewer.tick(FPS)

    viewer.quit()


if __name__ == "__main__":
    main()
