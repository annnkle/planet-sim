"""Rotatable globe with two toggleable modes:

  Simulation  -- the physics model in sim/model.py, driven by the irradiance slider
  Real Data   -- Berkeley Earth's actual Earth temperature, driven by the year + layer controls

Flip between them with the Mode buttons in the panel. A flat-map equivalent is planned separately.
"""

from sim.model import setup_world, step
from reference_data.climate_data import BerkeleyEarthTemperature
from planet_sim.grid import Grid
from planet_sim.globe_viewer import GlobeViewer

FPS = 30
DT = 1.0  # arbitrary time unit per tick until the model defines real units
MONTH = 7  # July snapshot; the dataset is monthly, real-data mode just fixes one month for now

SIM_STYLE = ("inferno", 220.0, 310.0)
# Fixed (not auto-scaled) so layers/years stay comparable, and anomaly is zero-centered on the
# diverging colormap's white midpoint -- the whole point of an anomaly map.
REAL_DATA_STYLE = {
    "nominal": ("coolwarm", -60.0, 40.0),
    "baseline": ("coolwarm", -60.0, 40.0),
    "anomaly": ("coolwarm", -8.0, 8.0),
}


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
    irradiance_slider = viewer.add_slider(
        "irradiance", min_val=800.0, max_val=1800.0, value=state.params["irradiance"], label="Solar irradiance (W/m^2)"
    )
    year_slider = viewer.add_slider("year", min_val=be.year_min, max_val=be.year_max, value=be.year_max, label="Year")
    layer_group = viewer.add_button_group(
        "layer", options=["nominal", "anomaly", "baseline"], active="nominal", label="Layer"
    )

    shown_style = None  # (mode,) or (mode, layer) -- forces a set_cmap on the first frame / on change
    loaded_data = None  # (year, layer) cache key for the real-data field
    cached_field = None

    running = True
    while running:
        actions = viewer.poll_events()
        if actions["quit"]:
            running = False
            continue

        sim_mode = mode_group.active == "simulation"
        irradiance_slider.visible = sim_mode
        year_slider.visible = not sim_mode
        layer_group.visible = not sim_mode

        if sim_mode:
            state.params["irradiance"] = irradiance_slider.value
            if shown_style != ("sim",):
                cmap, vmin, vmax = SIM_STYLE
                viewer.set_cmap(cmap)
                viewer.vmin, viewer.vmax = vmin, vmax
                shown_style = ("sim",)

            step(grid, terrain, state, DT)
            state.tick += 1
            field = state["temperature"]
        else:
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

        viewer.draw(field)
        viewer.tick(FPS)

    viewer.quit()


if __name__ == "__main__":
    main()
