"""Rotatable globe with two toggleable modes:

  Simulation  -- the physics model in sim/model.py. The panel's sliders are the settings for the
                 next run; the bar under the globe runs N years (computed a slice per frame, so
                 the window stays responsive), records every month into a Timeline, and scrubs /
                 plays it back and forth. Running from an earlier month replaces what came after.
  Real Data   -- Berkeley Earth's actual Earth temperature, driven by the year + layer controls

Flip between them with the Mode buttons in the panel. A flat-map equivalent is planned separately.
"""

import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pygame

from sim.model import (
    DAYS_PER_MONTH,
    GASES,
    MIN_FRACTION,
    MONTH_NAMES,
    SECONDS_PER_DAY,
    SOIL_CAPACITY_MM,
    calendar,
    ice_fraction,
    local_air_temperature,
    surface_wind,
    normalize_composition,
    setup_world,
    step,
)
from reference_data.climate_data import BerkeleyEarthTemperature
from planet_sim.grid import Grid
from planet_sim.globe_viewer import GlobeViewer
from planet_sim import koppen
from planet_sim.timeline import Timeline
from planet_sim.ui import Button, ButtonGroup, Scrubber, Slider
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
RAIN_STYLE = ("YlGnBu", 0.0, 10.0)  # mm/day
RAIN_LEGEND = {"title": "Rain, month mean (mm/day)", "ticks": [(v, f"{v:g}") for v in (0, 2, 4, 6, 8, 10)]}
# Fixed (not auto-scaled) so layers/years stay comparable, and anomaly is zero-centered on the
# diverging colormap's white midpoint -- the whole point of an anomaly map.
REAL_DATA_STYLE = {
    "nominal": ("coolwarm", -60.0, 40.0),
    "baseline": ("coolwarm", -60.0, 40.0),
    "anomaly": ("coolwarm", -8.0, 8.0),
}


def month_substeps(grid, terrain, state):
    """One tick (one month) of sub-steps, as a generator that yields after each sub-step, so a
    long run can be spread over many frames. When exhausted it has stored
    state["temperature_day_mean"] -- each tile's temperature averaged over the month's last day,
    one sample after each of that day's sub-steps (evenly spaced, 6 h apart) -- and advanced
    state.tick. A single end-of-month snapshot is always the same UTC time, which freezes half the
    planet at night; the day mean shows every tile on equal terms."""
    day_sum = grid.new_field()
    rain_sum = grid.new_field()
    temp_sum = grid.new_field()
    first_of_last_day = SUBSTEPS_PER_TICK - SUBSTEPS_PER_DAY
    for k in range(SUBSTEPS_PER_TICK):
        step(grid, terrain, state, DT)
        rain_sum += state["precipitation"]
        temp_sum += state["temperature"]
        if k >= first_of_last_day:
            day_sum += state["temperature"]
        yield
    state["temperature_day_mean"] = day_sum / SUBSTEPS_PER_DAY
    state["precipitation_month_mean"] = rain_sum / SUBSTEPS_PER_TICK  # kg/(m^2 s) over the month
    state["temperature_month_mean"] = temp_sum / SUBSTEPS_PER_TICK  # K, surface, over the month
    state.tick += 1  # one tick = one month


def advance_month(grid, terrain, state) -> None:
    """Run one whole month at once (see month_substeps)."""
    for _ in month_substeps(grid, terrain, state):
        pass


# Fields copied into every timeline frame: what the globe and the tile info show, plus what a run
# resumed from that frame needs (surface, air and smoothed surface temperature, water vapour, soil
# moisture; ice cover and albedo are recomputed from the smoothed temperature), and the monthly
# means the Köppen layer needs. ~6.2 MB per simulated year.
RECORDED_FIELDS = ("temperature_day_mean", "temperature", "air_temperature", "temperature_smoothed",
                   "water_vapour", "precipitation_month_mean", "soil_moisture", "temperature_month_mean")


class Run:
    """A run of `months` months, computed a slice at a time so the window stays responsive:
    advance() does sub-steps until its time budget is used up, recording each finished month into
    the timeline. cancel() abandons the month in progress and puts the state back exactly as it
    was at the start of that month, i.e. at the timeline's last frame."""

    def __init__(self, months: int):
        self.total = months
        self.done = 0
        self._month = None  # generator for the month in progress
        self._start = None  # exact copy of the state at that month's start, for cancel()

    def advance(self, grid, terrain, state, timeline, budget_s: float) -> bool:
        """Compute for about budget_s seconds. Returns True when the run is complete."""
        deadline = time.perf_counter() + budget_s
        while self.done < self.total:
            if self._month is None:
                self._start = ({n: state[n].copy() for n in RECORDED_FIELDS}, dict(state.params), state.tick)
                self._month = month_substeps(grid, terrain, state)
            try:
                next(self._month)
            except StopIteration:
                self._month = None
                self.done += 1
                timeline.record(state)
                continue
            if time.perf_counter() >= deadline:
                return False
        return True

    def cancel(self, state) -> None:
        if self._month is not None:
            fields, params, tick = self._start
            for n, a in fields.items():
                state[n] = a
            state.params.clear()
            state.params.update(params)
            state.tick = tick
            self._month = None


GAS_LABELS = {"N2": "N2 nitrogen", "O2": "O2 oxygen", "Ar": "Ar argon", "CO2": "CO2 carbon dioxide",
              "CH4": "CH4 methane", "H2O": "H2O water vapour"}


def format_fraction(x: float) -> str:
    """Mole fraction as %, ppm or ppb, whichever reads naturally."""
    if x >= 1e-3:
        return f"{x * 100:.3g} %"
    if x >= 1e-6:
        return f"{x * 1e6:.3g} ppm"
    return f"{x * 1e9:.3g} ppb"


def sync_composition(params: dict, gas_sliders: dict) -> None:
    """If a gas slider was moved, take its value, renormalize the mixture to sum to 1 (the other
    gases keep their mutual proportions) and push the result back into params and every slider.
    params must hold the sliders' previous values (it's how a moved slider is spotted)."""
    moved = {g: abs(np.log10(s.value) - np.log10(params[f"x_{g}"])) for g, s in gas_sliders.items()}
    changed = max(moved, key=moved.get)
    if moved[changed] < 1e-9:
        return
    fractions = {g: params[f"x_{g}"] for g in GASES}
    fractions[changed] = gas_sliders[changed].value
    for g, x in normalize_composition(fractions, changed).items():
        params[f"x_{g}"] = x
        gas_sliders[g].value = x


LAND_COLOR = np.array([62, 140, 62], dtype=np.float32)
WATER_COLOR = np.array([38, 92, 170], dtype=np.float32)
ICE_COLOR = np.array([240, 244, 250], dtype=np.float32)
SURFACE_LEGEND = {
    "title": "Surface",
    "swatches": [(LAND_COLOR, "Land"), (WATER_COLOR, "Water"), (ICE_COLOR, "Sea ice (paler = partial)")],
}


def surface_rgb(land_mask: np.ndarray, ice: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 map: land green, water blue, each blended toward white by its ice cover
    (0..1), so partly frozen tiles show as pale versions of their colour."""
    base = np.where(land_mask[..., None], LAND_COLOR, WATER_COLOR)
    rgb = base + ice[..., None] * (ICE_COLOR - base)
    return np.rint(rgb).astype(np.uint8)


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


def koppen_classes(timeline, index: int, grid, land_mask):
    """Köppen class per tile (planet_sim.koppen indices) from the 12 months ending at timeline
    frame `index`, or None before 12 months exist. A month's summer/winter is the hemisphere the
    sun was over at mid-month (the mean of its start and end subsolar latitude)."""
    if index < 12:
        return None
    window = [timeline[k] for k in range(index - 11, index + 1)]
    T = np.stack([f.fields["temperature_month_mean"] for f in window]) - 273.15
    P = np.stack([f.fields["precipitation_month_mean"] for f in window]) * SECONDS_PER_DAY * DAYS_PER_MONTH
    sun = np.array([0.5 * (timeline[k - 1].params["subsolar_lat"] + timeline[k].params["subsolar_lat"])
                    for k in range(index - 11, index + 1)])
    north = grid.latlon()[0][:, :1] >= 0.0  # (H, 1)
    summer = np.where(north[None], sun[:, None, None] > 0.0, sun[:, None, None] < 0.0)  # (12, H, 1)
    return koppen.classify(T, P, land_mask, summer)


def koppen_legend(classes) -> dict:
    """Swatches for the classes on the map, in the standard order."""
    present = sorted(set(np.unique(classes)) - {koppen.NO_CLASS})
    swatches = [(koppen.CLASSES[koppen.CODES[i]][1], koppen.CODES[i]) for i in present]  # names: tile info
    return {"title": "Köppen, last 12 months", "swatches": swatches, "columns": -(-len(swatches) // 8)}


def compass_from(u: float, v: float) -> str:
    """8-point compass direction a wind (u eastward, v northward) blows from."""
    angle = np.degrees(np.arctan2(-u, -v)) % 360.0  # bearing of the source, clockwise from north
    return ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[int((angle + 22.5) // 45.0) % 8]


def tile_info(grid, terrain, sim_fields, cell, sim_mode, field, layer, unit="K", params=None, climate=None) -> list:
    """Panel lines describing the clicked tile. Type is static terrain; temperature is whatever
    the globe is showing -- the sim's day-mean temperature (plus the instantaneous values at the
    end of the month), taken from sim_fields (the timeline frame on screen), or the selected
    Berkeley Earth layer -- converted to the display unit."""
    native, diff = field_units(sim_mode, layer)
    i, j = cell
    lat_lo, lat_hi, lon_lo, lon_hi = grid.cell_bounds(i, j)
    lines = [
        f"Tile (row {i}, col {j})",
        f"Lat {(lat_lo + lat_hi) / 2:+.1f}, lon {(lon_lo + lon_hi) / 2:+.1f}",
        f"Type: {'land' if terrain.land_mask[i, j] else 'water'}",
    ]
    if terrain.land_mask[i, j]:
        lines.append(f"Elevation: {terrain.elevation[i, j]:.0f} m")
    if sim_mode:
        lines.append(f"Temp (day mean): {format_temp(sim_fields['temperature_day_mean'][i, j], native, unit)}")
        lines.append(f"Temp (12:00 UTC): {format_temp(sim_fields['temperature'][i, j], native, unit)}")
        air_local = local_air_temperature(sim_fields["air_temperature"][i, j], terrain.elevation[i, j])
        lines.append(f"Air temp (12:00 UTC): {format_temp(air_local, native, unit)}")
        lines.append(f"Rain (month mean): {sim_fields['precipitation_month_mean'][i, j] * SECONDS_PER_DAY:.2f} mm/day")
        lines.append(f"Water vapour: {sim_fields['water_vapour'][i, j]:.1f} kg/m^2")
        if params is not None and "itcz_lat" in params:
            u, v = surface_wind((lat_lo + lat_hi) / 2, params["itcz_lat"])
            lines.append(f"Wind: {float(np.hypot(u, v)):.1f} m/s from {compass_from(float(u), float(v))}")
        if terrain.land_mask[i, j] and climate is not None:
            code = koppen.CODES[climate[i, j]]
            lines.append(f"Köppen: {code} ({koppen.CLASSES[code][0]})")
        if terrain.land_mask[i, j]:
            soil = sim_fields["soil_moisture"][i, j]
            lines.append(f"Soil moisture: {soil:.0f} mm ({soil / SOIL_CAPACITY_MM * 100:.0f}% full)")
        if not terrain.land_mask[i, j]:  # only water freezes over (no land ice without snowfall)
            ice = ice_fraction(sim_fields["temperature_smoothed"][i, j], terrain.land_mask[i, j])
            lines.append(f"Sea ice cover: {ice * 100:.0f}%")
    else:
        value = field[i, j]
        label = "Temperature" if layer == "nominal" else f"Temp {layer}"
        lines.append(f"{label}: no data" if np.isnan(value) else f"{label}: {format_temp(value, native, unit, diff)}")
    return lines


SLIDER_SETTINGS = ("irradiance", "axial_tilt_deg", "surface_pressure_bar", *(f"x_{g}" for g in GASES))
RUN_BUDGET_S = 0.1  # physics time per frame while a run is computing: ~8 FPS, ~85% of full speed
TIMELINE_DIR = Path("output/timelines")
PLAY_SPEEDS = {"1": 1.0, "4": 4.0, "12": 12.0}  # months of playback per second
SPEED_TEXTS = {"1": "1 mo/s", "4": "4 mo/s", "12": "1 yr/s"}
MESSAGE_S = 6.0  # how long a status message (saved / loaded / ...) stays in the bar


def frame_date(frame) -> str:
    year, month, day = calendar(SimpleNamespace(params=frame.params))
    return f"Year {year}, {MONTH_NAMES[month]} {day}"


def build_timeline_bar(viewer, years_default: int = 10) -> SimpleNamespace:
    """Widgets of the bottom bar, in bar-local coordinates (bar is viewport_w x GlobeViewer.BAR_H)."""
    w = viewer.viewport_w
    row_y, row_h = 58, ButtonGroup.BUTTON_H
    bar = SimpleNamespace()
    bar.scrubber = viewer.add_bar_widget("scrubber", Scrubber(pygame.Rect(16, 34, w - 32, 4)))
    bar.step_back = viewer.add_bar_widget("step_back", Button(pygame.Rect(16, row_y, 32, row_h), "<"))
    bar.play_back = viewer.add_bar_widget("play_back", Button(pygame.Rect(54, row_y, 72, row_h), "<< Play"))
    bar.play_fwd = viewer.add_bar_widget("play_fwd", Button(pygame.Rect(132, row_y, 72, row_h), "Play >>"))
    bar.step_fwd = viewer.add_bar_widget("step_fwd", Button(pygame.Rect(210, row_y, 32, row_h), ">"))
    bar.speed = viewer.add_bar_widget("speed", ButtonGroup((258, row_y), 200, "", list(PLAY_SPEEDS), "4", horizontal=True))
    bar.speed.texts = SPEED_TEXTS
    bar.years = viewer.add_bar_widget("years", Slider(
        pygame.Rect(480, row_y + row_h // 2 - 2, 150, 4), 1, 100, years_default, "Run length",
        fmt=lambda v: f"{round(v)} year" + ("" if round(v) == 1 else "s"),
    ))
    bar.run = viewer.add_bar_widget("run", Button(pygame.Rect(648, row_y, 100, row_h), "Run"))
    bar.save = viewer.add_bar_widget("save", Button(pygame.Rect(756, row_y, 60, row_h), "Save"))
    bar.load = viewer.add_bar_widget("load", Button(pygame.Rect(822, row_y, w - 16 - 822, row_h), "Load"))
    return bar


def clicks(button) -> int:
    n = 0
    while button.take_click():
        n += 1
    return n


def main():
    grid = Grid(width=180, height=90)
    terrain, state = setup_world(grid)
    be = BerkeleyEarthTemperature()

    # The timeline starts with the initial state as frame 0 (month 0, before anything has run).
    state["temperature_day_mean"] = state["temperature"].copy()
    state["precipitation_month_mean"] = grid.new_field(0.0)
    state["temperature_month_mean"] = state["temperature"].copy()
    timeline = Timeline(RECORDED_FIELDS)
    timeline.record(state)
    state_at = 0  # index of the frame `state` is exactly at, or None (mid-run, or after a load)
    # The sliders' values, kept apart from state.params: restoring a frame rewrites state.params,
    # and these are what the next run uses.
    settings = {k: state.params[k] for k in SLIDER_SETTINGS}

    viewer = GlobeViewer(
        grid, cmap=SIM_STYLE[0], vmin=SIM_STYLE[1], vmax=SIM_STYLE[2], land_mask=terrain.land_mask, panel_width=220
    )
    mode_group = viewer.add_button_group(
        "mode", options=["simulation", "real_data"], active="simulation", label="Mode"
    )
    unit_group = viewer.add_button_group("units", options=list(UNITS), active="K", label="Units", horizontal=True)
    below_shared = viewer.layout_mark()  # Simulation and Real Data widgets share the space below here

    # --- Simulation widgets: settings for the next run in the panel, the timeline in the bottom bar ---
    show_group = viewer.add_button_group("show", options=["temperature", "surface", "rain", "koppen"], active="temperature",
                                         label="Show", horizontal=True)
    show_group.texts = {"temperature": "temp", "surface": "ice", "koppen": "Köppen"}
    climate_cache = (None, None)  # (key of the 12 frames used, classes)
    tab_group = viewer.add_button_group("tab", options=["planet", "atmosphere"], active="planet", label="Settings", horizontal=True)
    below_tabs = viewer.layout_mark()  # each tab's sliders start here
    irradiance_slider = viewer.add_slider(
        "irradiance", min_val=800.0, max_val=1800.0, value=settings["irradiance"], label="Solar irradiance (W/m^2)"
    )
    tilt_slider = viewer.add_slider(
        "axial_tilt", min_val=0.0, max_val=180.0, value=settings["axial_tilt_deg"], label="Axial tilt (deg)"
    )
    planet_sliders = [irradiance_slider, tilt_slider]
    viewer.layout_reset(below_tabs)
    pressure_slider = viewer.add_slider(
        "pressure", min_val=0.0, max_val=10.0, value=settings["surface_pressure_bar"],
        label="Surface pressure", fmt=lambda v: f"{v:.2f} bar",
    )
    gas_sliders = {
        gas: viewer.add_slider(
            f"x_{gas}", min_val=MIN_FRACTION, max_val=1.0, value=settings[f"x_{gas}"],
            label=f"{GAS_LABELS[gas]}  (log scale)", log=True, fmt=format_fraction,
        )
        for gas in GASES
    }
    atmosphere_sliders = [pressure_slider, *gas_sliders.values()]
    bar = build_timeline_bar(viewer)

    # --- Real Data widgets ---
    viewer.layout_reset(below_shared)
    year_slider = viewer.add_slider("year", min_val=be.year_min, max_val=be.year_max, value=be.year_max, label="Year")
    layer_group = viewer.add_button_group(
        "layer", options=["nominal", "anomaly", "baseline"], active="nominal", label="Layer"
    )

    shown_style = None  # (mode,) or (mode, layer) -- forces a set_cmap on the first frame / on change
    loaded_data = None  # (year, layer) cache key for the real-data field
    cached_field = None
    view = 0  # timeline frame on screen
    play_dir = 0  # playback: +1 forward, -1 backward, 0 stopped
    play_acc = 0.0  # fractional months of playback carried between frames
    run = None  # the Run being computed, if any
    follow = True  # while running, keep showing the newest month (until the user scrubs away)
    message, message_until = "", 0.0
    last_time = time.perf_counter()

    def set_message(text: str) -> None:
        nonlocal message, message_until
        message, message_until = text, time.perf_counter() + MESSAGE_S

    def apply_settings_to_sliders() -> None:
        irradiance_slider.value = settings["irradiance"]
        tilt_slider.value = settings["axial_tilt_deg"]
        pressure_slider.value = settings["surface_pressure_bar"]
        for g, s in gas_sliders.items():
            s.value = settings[f"x_{g}"]

    running = True
    while running:
        actions = viewer.poll_events()
        if actions["quit"]:
            running = False
            continue
        now = time.perf_counter()
        frame_dt, last_time = now - last_time, now

        sim_mode = mode_group.active == "simulation"
        viewer.bar_visible = sim_mode
        show_group.visible = sim_mode
        tab_group.visible = sim_mode
        for s in planet_sliders:
            s.visible = sim_mode and tab_group.active == "planet"
        for s in atmosphere_sliders:
            s.visible = sim_mode and tab_group.active == "atmosphere"
        year_slider.visible = not sim_mode
        layer_group.visible = not sim_mode

        if sim_mode:
            settings["irradiance"] = irradiance_slider.value
            settings["axial_tilt_deg"] = tilt_slider.value
            settings["surface_pressure_bar"] = pressure_slider.value
            sync_composition(settings, gas_sliders)
            state.params.update(settings)  # a run in progress picks up slider changes from its next sub-step
            sim_style = RAIN_STYLE if show_group.active == "rain" else SIM_STYLE
            if shown_style != ("sim", sim_style):
                cmap, vmin, vmax = sim_style
                viewer.set_cmap(cmap)
                viewer.vmin, viewer.vmax = vmin, vmax
                shown_style = ("sim", sim_style)

            # --- timeline input ---
            last = len(timeline) - 1
            view = bar.scrubber.value  # the scrubber may have been dragged
            keys = actions["keys"]
            if bar.scrubber.dragging:
                play_dir = 0
            if (keys.count(pygame.K_SPACE) + clicks(bar.play_fwd)) % 2:
                play_dir = 0 if play_dir == 1 else 1
                if play_dir == 1 and view == last:
                    view = 0  # play from the start again
            if clicks(bar.play_back) % 2:
                play_dir = 0 if play_dir == -1 else -1
                if play_dir == -1 and view == 0:
                    view = last
            steps = keys.count(pygame.K_RIGHT) + clicks(bar.step_fwd) - keys.count(pygame.K_LEFT) - clicks(bar.step_back)
            if steps:
                play_dir = 0
                target = view + steps
                if target > last and run is None and view == last:
                    run, follow = Run(target - last), True  # stepping past the end computes more
                    if state_at != view:
                        timeline.restore(view, state)
                        state.params.update(settings)
                    state_at = None
                view = min(max(target, 0), last)
            if play_dir:
                play_acc += play_dir * PLAY_SPEEDS[bar.speed.active] * frame_dt
                n = int(play_acc)
                play_acc -= n
                view = min(max(view + n, 0), last)
                if (play_dir == 1 and view == last) or (play_dir == -1 and view == 0):
                    play_dir, play_acc = 0, 0.0  # reached the end it was heading for
            else:
                play_acc = 0.0

            if clicks(bar.run):
                if run is not None:
                    run.cancel(state)
                    set_message(f"Cancelled: kept {run.done} new month{'s' if run.done != 1 else ''}")
                    run, state_at = None, len(timeline) - 1
                else:
                    # Run from the month on screen: anything recorded after it is replaced.
                    dropped = timeline.truncate(view + 1)
                    if state_at != view:
                        timeline.restore(view, state)
                        state.params.update(settings)
                    months = 12 * round(bar.years.value)
                    run, follow, state_at, play_dir = Run(months), True, None, 0
                    if dropped:
                        set_message(f"Replaced {dropped} later month{'s' if dropped != 1 else ''}")

            if run is not None:
                follow = follow and view == len(timeline) - 1
                finished = run.advance(grid, terrain, state, timeline, RUN_BUDGET_S)
                if follow:
                    view = len(timeline) - 1
                if finished:
                    run, state_at = None, len(timeline) - 1

            if clicks(bar.save):
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                path = timeline.save(TIMELINE_DIR / f"run_{stamp}.npz")
                set_message(f"Saved {len(timeline) - 1} months to {path}")
            if clicks(bar.load):
                saved = sorted(TIMELINE_DIR.glob("*.npz"))
                if not saved:
                    set_message(f"No saved runs in {TIMELINE_DIR}/")
                else:
                    try:
                        loaded = Timeline.load(saved[-1], grid.shape())
                        missing = set(RECORDED_FIELDS) - set(loaded.field_names)
                        if missing:
                            raise ValueError(f"missing {', '.join(sorted(missing))}")
                    except (ValueError, OSError, KeyError) as e:
                        set_message(f"Can't load {saved[-1].name}: {e}")
                    else:
                        timeline, state_at, play_dir = loaded, None, 0
                        view = len(timeline) - 1
                        # The sliders take the loaded run's last settings, so Run continues it.
                        for k in SLIDER_SETTINGS:
                            if k in timeline[view].params:
                                settings[k] = timeline[view].params[k]
                        apply_settings_to_sliders()
                        set_message(f"Loaded {saved[-1].name}: {len(timeline) - 1} months")

            # --- bar state ---
            last = len(timeline) - 1
            view = min(max(view, 0), last)
            frame = timeline[view]
            sc = bar.scrubber
            sc.length, sc.pending, sc.value = len(timeline), (run.total - run.done if run else 0), view
            sc.text = f"{frame_date(frame)}   (month {view} of {last})"
            bar.play_fwd.text = "Pause" if play_dir == 1 else "Play >>"
            bar.play_back.text = "Pause" if play_dir == -1 else "<< Play"
            bar.run.text = "Cancel" if run else f"Run {round(bar.years.value)} yr"
            bar.save.enabled = bar.load.enabled = run is None
            changed = any(abs(settings[k] - frame.params.get(k, settings[k])) > 1e-9 * max(1.0, abs(settings[k]))
                          for k in SLIDER_SETTINGS)
            if run is not None:
                sc.right_text = f"Running: {run.done} / {run.total} months"
            elif now < message_until:
                sc.right_text = message
            elif changed:
                sc.right_text = "Settings differ from this month: Run to apply them from here"
            else:
                sc.right_text = f"{last} months recorded, {timeline.nbytes / 1e6:.0f} MB"

            viewer.axis_tilt_deg = frame.params["axial_tilt_deg"]
            sim_fields = frame.fields
            if show_group.active == "surface":
                field = surface_rgb(terrain.land_mask, ice_fraction(sim_fields["temperature_smoothed"], terrain.land_mask))
            elif show_group.active == "rain":
                field = sim_fields["precipitation_month_mean"] * SECONDS_PER_DAY  # mm/day
            else:
                field = sim_fields["temperature_day_mean"]
            key = tuple(id(timeline[k]) for k in range(max(0, view - 12), view + 1))
            if climate_cache[0] != key:
                climate_cache = (key, koppen_classes(timeline, view, grid, terrain.land_mask))
            climate = climate_cache[1]
            if show_group.active == "koppen":
                # before 12 months exist: plain land and water
                field = koppen.to_rgb(climate) if climate is not None else surface_rgb(terrain.land_mask, np.zeros(grid.shape()))
        else:
            climate = None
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
            sim_fields = None

        unit = unit_group.active
        hud_lines = []
        if viewer.selected_cell is not None:
            hud_lines += tile_info(grid, terrain, sim_fields, viewer.selected_cell, sim_mode, field, layer_group.active, unit,
                                   params=frame.params if sim_mode else None, climate=climate)
        if sim_mode:
            hud_lines.append(frame_date(frame))
            hud_lines.append(f"Sun over lat {frame.params['subsolar_lat']:+.1f}")
            hud_lines.append(f"Rain belt at lat {frame.params.get('itcz_lat', 0.0):+.1f}")
            if "greenhouse_emissivity" in frame.params:  # set by step(); absent in frame 0
                hud_lines.append(f"Greenhouse eps {frame.params['greenhouse_emissivity']:.3f}")
        if sim_mode and show_group.active == "surface":
            legend = SURFACE_LEGEND
        elif sim_mode and show_group.active == "rain":
            legend = RAIN_LEGEND
        elif sim_mode and show_group.active == "koppen":
            legend = koppen_legend(climate) if climate is not None else {"title": "Köppen: needs 12 months", "swatches": []}
        else:
            legend = legend_for(sim_mode, layer_group.active, unit, viewer.vmin, viewer.vmax)
        viewer.draw(field, hud_text="\n".join(hud_lines) or None, legend=legend)
        viewer.tick(FPS)

    viewer.quit()


if __name__ == "__main__":
    main()
