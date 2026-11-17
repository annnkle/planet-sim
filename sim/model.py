import numpy as np

from planet_sim.grid import Grid
from planet_sim.state import State
from planet_sim.terrain import Terrain

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 K^4)


def setup_world(grid: Grid) -> tuple:
    """Build the starting terrain + state for a run. Just wiring -- no physics here."""
    terrain = Terrain.from_earth(grid)

    state = State(grid)
    state.add_field("temperature", fill_value=288.0)
    state["albedo"] = np.where(terrain.land_mask, 0.3, 0.06)

    state.params["irradiance"] = 1361.0  # W/m^2, solar constant -- also wired to a UI slider
    state.params["subsolar_lon"] = 0.0  # degrees; the point directly under the sun right now
    state.params["rotation_deg_per_tick"] = 1.0  # how fast the subsolar point sweeps in longitude
    # J / (m^2 K): land's is a thin, poorly-mixed thermal skin; water's is a much deeper,
    # turbulently-mixed layer -- placeholders, refine as more mechanisms get added.
    state["heat_capacity"] = np.where(terrain.land_mask, 2.0e5, 4.2e7)

    return terrain, state


def step(grid: Grid, terrain: Terrain, state: State, dt: float) -> None:
    """One physics tick: no atmosphere, so nothing moves between cells -- Grid.roll_x /
    Grid.divergence aren't needed for this milestone, every cell updates independently.
    """
    # 1. advance the subsolar point in longitude, wrapped to (-180, 180] to match Grid's convention.
    # A latitude term (state.params["subsolar_lat"]) is the natural next addition, for seasons.
    lon = state.params["subsolar_lon"] + state.params["rotation_deg_per_tick"] * dt
    state.params["subsolar_lon"] = ((lon + 180.0) % 360.0) - 180.0

    # 2. incoming solar flux per cell: irradiance scaled by the cosine of the solar zenith angle
    # (the angle between straight-up and the sun -- 0 directly under the sun, >=90 deg at night).
    # With no subsolar latitude tracked yet (no seasons), the subsolar point sits on the equator,
    # so cos(zenith) reduces to cos(lat) * cos(lon - subsolar_lon); clipped at 0 for the night side.
    lat_grid, lon_grid = grid.latlon()
    cos_zenith = np.cos(np.radians(lat_grid)) * np.cos(np.radians(lon_grid - state.params["subsolar_lon"]))
    state["solar_flux"] = state.params["irradiance"] * np.clip(cos_zenith, 0.0, None)

    # 3. albedo is the reflected fraction (land 0.3, water 0.06 -- water reflects less, absorbs
    # more), so the absorbed fraction is (1 - albedo), not albedo itself.
    state["energy"] = (1.0 - state["albedo"]) * state["solar_flux"]

    # 4. radiate away as a blackbody (Stefan-Boltzmann) and integrate the net energy into
    # temperature through a per-area heat capacity -- a zero-dimensional energy balance per cell.
    emitted = STEFAN_BOLTZMANN * state["temperature"] ** 4
    net = state["energy"] - emitted
    state["temperature"] = state["temperature"] + net * dt / state["heat_capacity"]
