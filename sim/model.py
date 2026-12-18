import numpy as np

from planet_sim.grid import Grid
from planet_sim.state import State
from planet_sim.terrain import Terrain

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 K^4)
SECONDS_PER_DAY = 86400.0
DAYS_PER_MONTH = 30
MONTHS_PER_YEAR = 12
DAYS_PER_YEAR = DAYS_PER_MONTH * MONTHS_PER_YEAR
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def subsolar_latitude(day_of_year: float, tilt_deg: float, equinox_day: float, year_days: float) -> float:
    """Latitude (degrees) of the point directly under the sun, i.e. the solar declination.

    Circular orbit: the sun's longitude along the ecliptic, measured from the March equinox,
    grows uniformly through the year, L = 2*pi * (day - equinox_day) / year_days. Projecting a
    point at ecliptic longitude L onto the equator-tilted sky gives sin(decl) = sin(tilt) * sin(L):
    0 at both equinoxes, +tilt at the June solstice, -tilt at the December one.
    Ignores orbital eccentricity (Earth's ~1.7% shifts solstice/equinox timing by a few days).
    """
    L = 2.0 * np.pi * (day_of_year - equinox_day) / year_days
    return float(np.degrees(np.arcsin(np.sin(np.radians(tilt_deg)) * np.sin(L))))


def calendar(state: State) -> tuple:
    """(year, month_index, day_of_month), all counted from 1 except month_index (0 = Jan), for state's sim time."""
    day = state.params["time_s"] / state.params["day_length_s"]
    year, day_of_year = divmod(day, state.params["year_length_days"])
    month, day_of_month = divmod(day_of_year, DAYS_PER_MONTH)
    return int(year) + 1, int(month), int(day_of_month) + 1


def setup_world(grid: Grid) -> tuple:
    """Build the starting terrain + state for a run. Just wiring -- no physics here."""
    terrain = Terrain.from_earth(grid)

    state = State(grid)
    state.add_field("temperature", fill_value=288.0)
    state["albedo"] = np.where(terrain.land_mask, 0.3, 0.06)

    state.params["irradiance"] = 1361.0  # W/m^2, solar constant -- also wired to a UI slider
    state.params["axial_tilt_deg"] = 23.44  # degrees, Earth's obliquity -- wired to a UI slider

    # Calendar. Model year = 12 months x 30 days = 360 days (not 365.25), so a month is always a
    # whole number of days and month N always lands on the same point in the seasons.
    # t = 0 is Jan 1 at 12:00 UTC (sun over longitude 0).
    state.params["time_s"] = 0.0  # sim seconds elapsed since t = 0
    state.params["day_length_s"] = SECONDS_PER_DAY
    state.params["year_length_days"] = DAYS_PER_YEAR
    # Day of year when the sun crosses the equator heading north (March equinox). Earth's is
    # ~Mar 20 = day 79 of 365.25, scaled to the 360-day year.
    state.params["vernal_equinox_day"] = 79.0 * DAYS_PER_YEAR / 365.25

    state.params["subsolar_lon"] = 0.0  # degrees; the point directly under the sun right now
    state.params["subsolar_lat"] = 0.0  # degrees; set from the date and axial tilt by step()
    # how fast the subsolar point sweeps in longitude, per second of sim time (dt is in seconds)
    state.params["rotation_deg_per_s"] = 360.0 / SECONDS_PER_DAY
    # J / (m^2 K): land's is a thin, poorly-mixed thermal skin; water's is a much deeper,
    # turbulently-mixed layer -- placeholders, refine as more mechanisms get added.
    state["heat_capacity"] = np.where(terrain.land_mask, 2.0e5, 4.2e7)

    return terrain, state


def step(grid: Grid, terrain: Terrain, state: State, dt: float) -> None:
    """One physics tick: no atmosphere, so nothing moves between cells -- Grid.roll_x /
    Grid.divergence aren't needed for this milestone, every cell updates independently.
    """
    # 1. advance the clock and the sun. Longitude: the planet's spin, wrapped to (-180, 180] to
    # match Grid's convention. Latitude: the seasons -- the solar declination for today's date.
    p = state.params
    p["time_s"] += dt
    lon = p["subsolar_lon"] + p["rotation_deg_per_s"] * dt
    p["subsolar_lon"] = ((lon + 180.0) % 360.0) - 180.0
    day_of_year = (p["time_s"] / p["day_length_s"]) % p["year_length_days"]
    p["subsolar_lat"] = subsolar_latitude(day_of_year, p["axial_tilt_deg"], p["vernal_equinox_day"], p["year_length_days"])

    # 2. incoming solar flux per cell: irradiance scaled by the cosine of the solar zenith angle
    # (the angle between straight-up and the sun -- 0 directly under the sun, >=90 deg at night).
    # cos(zenith) is the dot product of the local vertical (lat, lon) with the direction to the
    # subsolar point (decl, subsolar_lon), both unit vectors on the sphere:
    #   cos z = sin(lat) sin(decl) + cos(lat) cos(decl) cos(lon - subsolar_lon)
    # clipped at 0 for the night side. Computed as (H,1) columns plus (H,1) * (1,W) row, which
    # broadcasts to the full (H,W) grid with H+W cosines instead of 2*H*W.
    lat_grid, lon_grid = grid.latlon()
    lat = np.radians(lat_grid[:, :1])
    decl = np.radians(p["subsolar_lat"])
    cos_dlon = np.cos(np.radians(lon_grid[:1, :] - p["subsolar_lon"]))
    cos_zenith = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * cos_dlon
    state["solar_flux"] = state.params["irradiance"] * np.clip(cos_zenith, 0.0, None)

    # 3. albedo is the reflected fraction (land 0.3, water 0.06 -- water reflects less, absorbs
    # more), so the absorbed fraction is (1 - albedo), not albedo itself.
    state["energy"] = (1.0 - state["albedo"]) * state["solar_flux"]

    # 4. radiate away as a blackbody (Stefan-Boltzmann) and integrate the net energy into
    # temperature through a per-area heat capacity -- a zero-dimensional energy balance per cell.
    emitted = STEFAN_BOLTZMANN * np.square(np.square(state["temperature"]))  # T^4; ~15x faster than ** 4
    net = state["energy"] - emitted
    state["temperature"] = state["temperature"] + net * dt / state["heat_capacity"]
