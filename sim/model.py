import numpy as np

from planet_sim.advection import Advection
from planet_sim.diffusion import ImplicitDiffusion
from planet_sim.grid import Grid
from planet_sim.state import State
from planet_sim.terrain import Terrain

STEFAN_BOLTZMANN = 5.670374419e-8  # W / (m^2 K^4)
SECONDS_PER_DAY = 86400.0
DAYS_PER_MONTH = 30
MONTHS_PER_YEAR = 12
DAYS_PER_YEAR = DAYS_PER_MONTH * MONTHS_PER_YEAR
MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
GRAVITY = 9.81  # m/s^2
CP_AIR = 1004.0  # J/(kg K), specific heat of dry air at constant pressure
PA_PER_BAR = 1.0e5


def update_air_heat_capacity(grid: Grid, state: State) -> None:
    """state["air_heat_capacity"], J/(m^2 K): heat needed to warm a tile's whole air column by 1 K.

    The column's mass per m^2 is surface pressure / g (hydrostatic: the weight of the air above
    is what the pressure holds up), so C_air = cp * p / g -- about 1.04e7 at 1.013 bar, ~50x the
    land value. Uniform: the sea-level column everywhere, even over high ground (see
    LAPSE_RATE_K_PER_M). Called from step() too, so the pressure slider takes effect immediately.
    Note: at 0 bar it is 0 -- anything that later divides by it must handle the airless case.
    """
    column_mass = state.params["surface_pressure_bar"] * PA_PER_BAR / GRAVITY  # kg/m^2
    state["air_heat_capacity"] = grid.new_field(CP_AIR * column_mass)


# Atmosphere composition: mole fractions that always sum to 1, plus surface pressure. Earth-like
# defaults (dry air plus ~0.25% water vapour, the rough global mean), renormalized at setup.
GASES = ("N2", "O2", "Ar", "CO2", "CH4", "H2O")
EARTH_COMPOSITION = {"N2": 0.7808, "O2": 0.2095, "Ar": 0.0093, "CO2": 420e-6, "CH4": 1.9e-6, "H2O": 0.0025}
MIN_FRACTION = 1e-9  # 1 ppb: floor for any gas, so the log-scale sliders and renormalization stay finite


def normalize_composition(fractions: dict, changed=None) -> dict:
    """Mole fractions rescaled to sum to 1. If `changed` names a gas, that gas keeps its value
    (clamped so the others can keep at least MIN_FRACTION each) and the others share the rest in
    their existing proportions; otherwise all are scaled together."""
    f = {g: max(float(fractions[g]), MIN_FRACTION) for g in GASES}
    if changed is None:
        return _share(f, list(GASES), 1.0)
    others = [g for g in GASES if g != changed]
    x = min(f[changed], 1.0 - MIN_FRACTION * len(others))
    return {changed: x, **_share(f, others, 1.0 - x)}


def _share(f: dict, gases: list, budget: float) -> dict:
    """Split budget among gases in proportion to f; any that would fall below MIN_FRACTION are
    pinned to it and the remainder re-shared among the rest, so the parts sum exactly to budget."""
    out, free = {}, list(gases)
    while free:
        left = budget - MIN_FRACTION * (len(gases) - len(free))
        total = sum(f[g] for g in free)
        pinned = [g for g in free if f[g] * left / total < MIN_FRACTION]
        if not pinned:
            out.update({g: f[g] * left / total for g in free})
            break
        for g in pinned:
            out[g] = MIN_FRACTION
            free.remove(g)
    return out


# --- Greenhouse: composition + pressure -> infrared emissivity of the one-layer atmosphere ---
# Gray-atmosphere optical depth tau, emissivity eps = 1 - exp(-tau). Each greenhouse gas adds
# TAU_EARTH * share * f(r), where r is its column amount relative to Earth's (mole fraction x
# surface pressure) and f saturates logarithmically -- the reason each doubling of CO2 adds a
# similar warming. The sum is multiplied by p / p_earth for pressure broadening (denser air
# absorbs over wider wavebands). N2, O2, Ar are infrared-transparent and contribute nothing,
# except by setting the pressure. Earth's mix gives tau = TAU_EARTH exactly.
P_EARTH_BAR = 1.013
EARTH_FRACTIONS = normalize_composition(EARTH_COMPOSITION)
GREENHOUSE_SHARE = {"H2O": 0.65, "CO2": 0.30, "CH4": 0.05}  # rough split of Earth's clear-sky greenhouse
LOG_SATURATION = 10.0  # f(r) = ln(1 + b r) / ln(1 + b): ~linear for traces, logarithmic for large r
# Calibrated so Earth's composition gives an annual global-mean surface temperature of ~288 K in
# this model (eps = 0.75 at sea level), with the sensible heat exchange, lapse-rate offset,
# sea-ice albedo, air heat transport, water cycle (soil moisture included), winds and elevation
# below (sea ice on ~6% of the surface vs Earth's ~5%). Lower than the textbook one-layer 0.78
# because there are no clouds, so the planet reflects less sunlight. Recalibrate if the
# constants below change.
TAU_EARTH = 1.388
# Ground-air sensible heat exchange coefficient at Earth's surface pressure, W/(m^2 K): the
# typical bulk value rho * cp * C_H * U (~1.2 kg/m3 * 1004 J/kg/K * ~1.3e-3 * ~10 m/s ~ 15).
# Scaled by pressure / Earth's in step(), since it is proportional to air density.
SENSIBLE_HEAT_K_EARTH = 15.0
# How much colder the air that radiates to space is than the near-surface air Ta, K: Earth's
# ~6.5 K/km lapse rate times an emission height of ~5 km is ~30 K. Fixed for now; a thicker or
# more opaque atmosphere would really emit from higher up (larger offset).
LAPSE_OFFSET_K = 30.0

# Ice-albedo feedback, sea ice only. Cover rises linearly from none at ICE_T_NONE to full at
# ICE_T_FULL (smoothed surface temperature, K); a ramp rather than a switch at freezing, so
# cover changes gradually and a tile doesn't flip between bright and dark. Land gets no ice:
# land ice needs snowfall, and there is no water cycle yet -- with ice on any cold land, winter
# froze the subtropical deserts and their albedo kept them frozen all year.
ICE_ALBEDO = 0.6  # sea ice ~0.5-0.7
ICE_T_NONE = 273.15
ICE_T_FULL = 263.15
ICE_RESPONSE_DAYS = 10.0  # time constant of the smoothed temperature ice cover follows


PLANET_RADIUS_M = 6.371e6
# Eddy diffusivity of the air layer's horizontal heat transport, m^2/s. Energy-balance models
# fit Earth with D ~ 0.4-0.5 W/(m^2 K) in d/dx(D (1-x^2) dT/dx), x = sin(lat), which is
# kappa = D R^2 / C_air ~ 2e6 m^2/s for a 1-bar column.
AIR_DIFFUSIVITY = 2.0e6
TRANSPORT_INTERVAL_S = SECONDS_PER_DAY  # step() applies transport once per this much sim time

# Water cycle, per column: open water and wet soil evaporate into the air layer's water vapour,
# vapour above a critical relative humidity rains out, and the latent heat moves with it (taken
# from the surface on evaporation, given to the air on condensation). Land stores water in a
# soil "bucket" (Manabe 1969): rain fills it, evaporation drains it, and what overflows runs off
# to the sea (which never runs dry). No snowpack: cold-season land rain goes into the soil too.
LATENT_HEAT_J_PER_KG = 2.5e6  # of vaporization, near 0-20 C
# Water vapour is concentrated low down (scale height ~2 km vs ~8 km for air), so the column's
# vapour capacity is the near-surface saturation specific humidity times this fraction of the
# column's air mass. Gives ~40 kg/m^2 at saturation over the tropics, ~5 over the poles.
VAPOUR_SCALE = 0.25
# Bulk evaporation coefficient rho * C_E * U, kg/(m^2 s), at Earth's pressure (~1.2 kg/m3 *
# 1.3e-3 * 10 m/s): E = coeff * (q_sat(sea surface) - q_air). Scaled with air density (pressure).
EVAPORATION_COEFF_EARTH = 0.0156
RAIN_RH = 0.8  # relative humidity of the column above which vapour rains out
SOIL_CAPACITY_MM = 150.0  # water a land tile's soil holds, kg/m^2 (= mm); the bucket's size
SOIL_WET = 0.75  # soil evaporates freely above this fraction of capacity, proportionally less below
RAIN_TIMESCALE_S = SECONDS_PER_DAY  # e-folding time for the excess above RAIN_RH to rain out
VAPOUR_DIFFUSIVITY = AIR_DIFFUSIVITY  # eddies mix vapour like heat, m^2/s


# Elevation (terrain.elevation, m; land only). The air layer's temperature Ta is the near-surface
# air reduced to sea level, so the mixing and winds of step 7 compare like with like and don't
# carry heat uphill. The air actually touching a tile's ground is colder by the lapse rate,
#   T_local = Ta - LAPSE_RATE_K_PER_M * elevation,
# and that is what the ground exchanges heat with (step 5), feels as back-radiation (step 4) and
# rains out at (step 6, so moist air climbing onto high ground loses its water). A high tile also
# has less air above it, p = p_surface * exp(-elevation / SCALE_HEIGHT_M), and its greenhouse
# optical depth shrinks in proportion. The air's heat capacity stays the sea-level column's
# everywhere (the transport solvers assume one value).
LAPSE_RATE_K_PER_M = 6.5e-3  # standard atmosphere
SCALE_HEIGHT_M = 8000.0


def local_air_temperature(air_temperature: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    """Temperature of the air at the ground (K), from the sea-level-reduced air temperature."""
    return air_temperature - LAPSE_RATE_K_PER_M * elevation


# Prescribed surface winds: the three-cell circulation (Hadley, Ferrel, polar) as a function of
# latitude, centred on a rain belt (the ITCZ) that follows the sun north and south over the year.
# Not computed from pressure: a fixed pattern, so convergence into the rain belt and divergence
# out of the subtropics -- which make rainforests and deserts -- exist without a dynamical core.
# The ITCZ sits ITCZ_SWING x the solar declination from ITCZ_LAG_DAYS ago (Earth: ~0-10 N,
# lagging the sun by a month or two). Latitudes are mapped so each hemisphere spans 0-90 from
# the ITCZ to its pole, and the cells sit at 0-30, 30-60, 60-90 of that.
ITCZ_SWING = 0.4
ITCZ_LAG_DAYS = 30.0
# Peak speeds per cell, m/s: (Hadley, Ferrel, polar). u > 0 westerly (eastward), v toward/away
# from the ITCZ per the cell: trades blow toward it and from the east; mid-latitude westerlies
# blow poleward; polar easterlies blow toward the equator.
WIND_U_PEAK = (6.0, 8.0, 4.0)
WIND_V_PEAK = (1.5, 0.5, 0.5)


def itcz_latitude(params: dict) -> float:
    """Latitude (degrees) of the rain belt the winds converge into, for the current sim time."""
    day_of_year = (params["time_s"] / params["day_length_s"] - ITCZ_LAG_DAYS) % params["year_length_days"]
    decl = subsolar_latitude(day_of_year, params["axial_tilt_deg"], params["vernal_equinox_day"], params["year_length_days"])
    return ITCZ_SWING * decl


def surface_wind(lat_deg: np.ndarray, itcz_lat: float) -> tuple:
    """(u, v), m/s, eastward and northward surface wind at latitudes lat_deg (any shape).

    x = latitude measured from the ITCZ, stretched to reach +-90 at the poles. Then
      u = -U_cell sin(6|x|)   easterly trades (0-30), westerlies (30-60), polar easterlies (60-90)
      v = -V_cell sin(6x)     toward the ITCZ in the Hadley and polar cells, poleward in Ferrel
    sin(6x) is 0 at the cell boundaries and at the poles, so the wind is continuous and v = 0
    at the poles."""
    lat = np.asarray(lat_deg, dtype=float)
    x = np.where(lat >= itcz_lat, (lat - itcz_lat) * 90.0 / (90.0 - itcz_lat), (lat - itcz_lat) * 90.0 / (90.0 + itcz_lat))
    ax = np.abs(x)
    cell = np.minimum((ax // 30.0).astype(int), 2)
    U = np.asarray(WIND_U_PEAK)[cell]
    V = np.asarray(WIND_V_PEAK)[cell]
    u = -U * np.sin(np.radians(6.0 * ax))
    v = -V * np.sin(np.radians(6.0 * x))
    return u, v


def saturation_specific_humidity(T: np.ndarray, pressure_pa: float) -> np.ndarray:
    """Saturation specific humidity, kg/kg, over water at temperature T (K) and air pressure
    pressure_pa: Bolton's (1980) fit to the Clausius-Clapeyron relation for the saturation
    vapour pressure, e_s = 611.2 exp(17.67 (T - 273.15) / (T - 29.65)) Pa, then
    q = 0.622 e / (p - 0.378 e). e is capped below p, so it stays finite as T nears boiling."""
    e_s = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    e = np.minimum(e_s, 0.99 * pressure_pa)
    return 0.622 * e / (pressure_pa - 0.378 * e)


def vapour_capacity(T: np.ndarray, pressure_pa: float) -> np.ndarray:
    """Column water vapour at saturation, kg/m^2, for near-surface air temperature T (K)."""
    return saturation_specific_humidity(T, pressure_pa) * (pressure_pa / GRAVITY) * VAPOUR_SCALE


def ice_fraction(temperature_smoothed: np.ndarray, land_mask: np.ndarray) -> np.ndarray:
    """Ice cover, 0..1, for a smoothed surface temperature field (K): sea ice on water tiles,
    always 0 on land."""
    cover = np.clip((ICE_T_NONE - temperature_smoothed) / (ICE_T_NONE - ICE_T_FULL), 0.0, 1.0)
    return np.where(land_mask, 0.0, cover)


def greenhouse_emissivity(params: dict) -> float:
    """Infrared emissivity (= absorptivity) eps of the air layer, 0..1, from params' composition
    and surface pressure. 0 for an airless planet."""
    p = params["surface_pressure_bar"]
    if p <= 0.0:
        return 0.0
    b = LOG_SATURATION
    tau = 0.0
    for gas, share in GREENHOUSE_SHARE.items():
        r = params[f"x_{gas}"] * p / (EARTH_FRACTIONS[gas] * P_EARTH_BAR)
        tau += share * np.log1p(b * r) / np.log1p(b)
    tau *= TAU_EARTH * p / P_EARTH_BAR
    return float(-np.expm1(-tau))  # 1 - exp(-tau), exact for small tau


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
    state.add_field("temperature", fill_value=288.0)  # surface (ground / sea) temperature, K
    # Air temperature, K: one well-mixed layer per column above each tile, separate from the
    # surface. Starts equal to it; not used by step() yet.
    state.add_field("air_temperature", fill_value=288.0)
    # Albedo of ice-free ground / sea; step() blends it toward ICE_ALBEDO by ice cover each step.
    state["bare_albedo"] = np.where(terrain.land_mask, 0.3, 0.06)
    # Surface temperature smoothed over ICE_RESPONSE_DAYS: what ice cover follows, so it tracks
    # the weather and seasons but not the day-night swing. Part of the state a run resumes from.
    state.add_field("temperature_smoothed", fill_value=288.0)
    # Water vapour in each column, kg/m^2 (= mm of liquid water if it all rained out). Starts at
    # 70% of saturation for the starting air temperature. Part of the state a run resumes from.
    state["water_vapour"] = 0.7 * vapour_capacity(state["air_temperature"], 1.013 * PA_PER_BAR)
    state.add_field("precipitation")  # kg/(m^2 s), this step's rain (x 86400 = mm/day)
    state.add_field("evaporation")  # kg/(m^2 s)
    state.add_field("runoff")  # kg/(m^2 s), land water overflowing the soil bucket
    # Soil water in each land tile's bucket, kg/m^2 (= mm); 0 at sea. Starts half full. Part of
    # the state a run resumes from.
    state["soil_moisture"] = np.where(terrain.land_mask, 0.5 * SOIL_CAPACITY_MM, 0.0)

    state.params["irradiance"] = 1361.0  # W/m^2, solar constant -- also wired to a UI slider
    state.params["axial_tilt_deg"] = 23.44  # degrees, Earth's obliquity -- wired to a UI slider

    # Atmosphere -- wired to UI sliders; not used by step() yet.
    state.params["surface_pressure_bar"] = 1.013
    for gas, x in normalize_composition(EARTH_COMPOSITION).items():
        state.params[f"x_{gas}"] = x  # mole fraction, all x_* sum to 1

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
    state.params["itcz_lat"] = 0.0  # degrees; the rain belt the winds converge into, set by step()
    # how fast the subsolar point sweeps in longitude, per second of sim time (dt is in seconds)
    state.params["rotation_deg_per_s"] = 360.0 / SECONDS_PER_DAY
    # sim seconds since step() last applied horizontal transport (it runs once per interval)
    state.params["transport_elapsed_s"] = 0.0
    # J / (m^2 K): land's is a thin, poorly-mixed thermal skin; water's is a much deeper,
    # turbulently-mixed layer -- placeholders, refine as more mechanisms get added.
    state["heat_capacity"] = np.where(terrain.land_mask, 2.0e5, 4.2e7)  # surface; the air's is below
    update_air_heat_capacity(grid, state)

    return terrain, state


def step(grid: Grid, terrain: Terrain, state: State, dt: float) -> None:
    """One physics tick of dt seconds. Steps 1-6 and 8 update each column on its own; step 7
    moves water vapour and air heat between columns: carried by the prescribed winds and mixed
    by eddies, once per TRANSPORT_INTERVAL_S."""
    # 1. advance the clock and the sun. Longitude: the planet's spin, wrapped to (-180, 180] to
    # match Grid's convention. Latitude: the seasons -- the solar declination for today's date.
    p = state.params
    update_air_heat_capacity(grid, state)  # follows the pressure slider; not used below yet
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

    # 3. albedo is the reflected fraction, so the absorbed fraction is (1 - albedo). Bare land
    # reflects 0.3 and open water 0.06 (water reflects less, absorbs more); sea ice blends
    # water's toward ICE_ALBEDO -- the ice-albedo feedback.
    ice = ice_fraction(state["temperature_smoothed"], terrain.land_mask)
    state["ice_fraction"] = ice  # diagnostic: 0 = ice-free, 1 = fully covered
    bare = state["bare_albedo"]
    state["albedo"] = bare + ice * (ICE_ALBEDO - bare)
    state["energy"] = (1.0 - state["albedo"]) * state["solar_flux"]

    # 4. one-layer greenhouse, per column. The air is transparent to sunlight (all of step 3's
    # energy reaches the surface) but absorbs a fraction eps of the surface's infrared and, by
    # Kirchhoff's law, emits with the same eps. Ta is the near-surface air (the air step 5
    # exchanges heat with), so it radiates down to the surface at Ta; but infrared escapes to
    # space from higher, colder air, so it radiates up at Ta - LAPSE_OFFSET_K. Budgets, W/m^2:
    #   surface:  absorbed sunlight + eps*sigma*Ta^4 - sigma*Ts^4
    #   air:      eps*sigma*Ts^4 - eps*sigma*Ta^4 - eps*sigma*(Ta - offset)^4
    # Both are integrated through their own heat capacities from this step's starting Ts, Ta.
    # The offset is what keeps a greenhouse when step 5 pulls Ta toward Ts: an air layer as warm
    # as the ground, radiating at its own temperature, would trap nothing.
    # eps = 0 (or no air) leaves exactly the airless surface balance.
    # Elevation: eps is the sea-level column's; a tile at height z has optical depth
    # tau * exp(-z / H), so eps_z = 1 - (1 - eps)^exp(-z/H), and the air radiating down to it is
    # the local air, Ta - lapse * z. The top still radiates at Ta - offset (the emission level is
    # set by the whole atmosphere, not by the ground under it).
    eps0 = greenhouse_emissivity(p)
    p["greenhouse_emissivity"] = eps0
    elevation = terrain.elevation
    key = ("eps_elevation", eps0, id(elevation))
    if state.cache.get("eps_key") != key:
        state.cache["eps"] = -np.expm1(np.log1p(-min(eps0, 1.0 - 1e-15)) * np.exp(-elevation / SCALE_HEIGHT_M))
        state.cache["eps_key"] = key
    eps = state.cache["eps"]
    Ts = state["temperature"]
    Ta = state["air_temperature"]
    T_local = local_air_temperature(Ta, elevation)
    T_top = np.maximum(Ta - LAPSE_OFFSET_K, 0.0)  # temperature the air radiates to space at
    surface_emit = STEFAN_BOLTZMANN * np.square(np.square(Ts))  # sigma Ts^4 (T^4 as squares: ~15x faster)
    air_down = eps * STEFAN_BOLTZMANN * np.square(np.square(T_local))  # to the surface
    air_up = eps * STEFAN_BOLTZMANN * np.square(np.square(T_top))  # to space
    state["outgoing_longwave"] = (1.0 - eps) * surface_emit + air_up  # W/m^2 leaving to space (diagnostic)
    surface_net = state["energy"] + air_down - surface_emit
    air_net = eps * surface_emit - air_down - air_up

    state["temperature"] = Ts + surface_net * dt / state["heat_capacity"]

    # Thin air: a forward step is unstable once dt/C_air * d(air loss)/dTa > 2; that derivative
    # is 4*eps*sigma*(Ta^3 + T_top^3) <= 8*eps*sigma*Ta^3, used here as a safe bound (trips below
    # ~0.01 bar at 6 h steps). Such a column holds too little heat to lag the surface, so it is
    # set straight to the no-offset radiative equilibrium Ta = Ts / 2^(1/4) -- a near-airless
    # column has no altitude for the lapse-rate offset to describe. The switch happens at 1, not
    # 2, to stay well clear of the oscillating regime. Airless (C_air = 0) columns take the same
    # value, which nothing uses (eps = 0 there).
    C_air = state["air_heat_capacity"]
    Ta3 = Ta * Ta * Ta  # ~10x faster than Ta**3
    air_rate = np.divide(8.0 * eps * STEFAN_BOLTZMANN * Ta3 * dt, C_air, out=np.full_like(C_air, np.inf), where=C_air > 0)
    stepped = Ta + np.divide(air_net * dt, C_air, out=np.zeros_like(C_air), where=C_air > 0)
    state["air_temperature"] = np.where(air_rate > 1.0, Ts * 2.0**-0.25 + LAPSE_RATE_K_PER_M * elevation, stepped)

    # 5. sensible heat: direct ground<->air exchange (conduction + convection), H = k (Ts - T_local),
    # W/m^2, positive when the ground warms the air. k scales with air density, i.e. with
    # pressure, so an airless planet has none. A forward step would be unstable on land (land's
    # stability number with k ~ 15 is ~2.2 at 6 h), so the exchange is applied exactly: on its
    # own it conserves Cs*Ts + Ca*Ta and decays the difference D = Ts - Ta as
    #   D(t + dt) = D(t) * exp(-k (1/Cs + 1/Ca) dt),
    # which is stable for any dt. (Operator splitting: radiation above, then this.)
    k = SENSIBLE_HEAT_K_EARTH * p["surface_pressure_bar"] / P_EARTH_BAR
    p["sensible_heat_k"] = k
    Ts = state["temperature"]
    Ta = state["air_temperature"]
    Cs = state["heat_capacity"]
    if k > 0.0:
        # Per-cell coefficients depend only on k, dt and the heat capacities: cached until one changes.
        key = (k, dt, p["surface_pressure_bar"], id(Cs))
        if state.cache.get("exchange_key") != key:
            w = C_air / (Cs + C_air)  # share of the gap change the surface takes
            state.cache["exchange"] = (np.exp(-k * (1.0 / Cs + 1.0 / C_air) * dt), w, Cs * w / dt)
            state.cache["exchange_key"] = key
        decay, w, flux_coeff = state.cache["exchange"]
        D = Ts - local_air_temperature(Ta, elevation)  # the gap to the air at the ground
        dD = D - D * decay  # how much the gap closes this step
        # Equivalent to Ts_new = (Cs Ts + Ca Ta + Ca D_new) / (Cs + Ca): conserves Cs*Ts + Ca*Ta
        # (the lapse shift is a constant per tile, so it moves with Ta).
        Ts_new = Ts - w * dD
        state["sensible_heat_flux"] = flux_coeff * dD  # mean H over this step, W/m^2
        state["temperature"] = Ts_new
        state["air_temperature"] = Ts_new - (D - dD) + LAPSE_RATE_K_PER_M * elevation
    else:
        state["sensible_heat_flux"] = grid.new_field(0.0)

    # 6. water cycle, per column (constants and assumptions next to LATENT_HEAT_J_PER_KG).
    #   evaporation  E = coeff * wetness * max(q_sat(Ts) - q_air, 0)            kg/(m^2 s)
    #                wetness: open sea 1 - ice cover; land min(1, soil / (SOIL_WET * capacity))
    #                (the "bucket" model), never more than the soil holds
    #   rain         the vapour above RAIN_RH * capacity(Ta), removed with e-folding time
    #                RAIN_TIMESCALE_S (exactly: a fraction 1 - exp(-dt/tau) of it per step)
    #   soil         land rain fills the bucket; above SOIL_CAPACITY_MM it runs off (to the sea)
    #   latent heat  the surface loses L*E, the air gains L*P
    # q_air = vapour / (column air mass * VAPOUR_SCALE), consistent with vapour_capacity().
    # Evaporative cooling is implicit in Ts: land's thermal skin is so thin that a forward step
    # (stability number dt * L * dE/dTs / Cs ~ 3.4 for wet land at 6 h) would oscillate. E is
    # linearized about this step's Ts and solved together with the cooling it causes, and the
    # same E is applied to the vapour, so Cs*Ts + Ca*Ta + L*vapour is still conserved exactly.
    p_pa = p["surface_pressure_bar"] * PA_PER_BAR
    if p_pa > 0.0:
        Ts = state["temperature"]
        Ta = state["air_temperature"]
        vapour = state["water_vapour"]
        soil = state["soil_moisture"]
        land = terrain.land_mask
        column = p_pa / GRAVITY * VAPOUR_SCALE
        wetness = np.where(land, np.minimum(1.0, soil / (SOIL_WET * SOIL_CAPACITY_MM)), 1.0 - ice)
        coeff = EVAPORATION_COEFF_EARTH * p["surface_pressure_bar"] / P_EARTH_BAR * wetness
        q_s = saturation_specific_humidity(Ts, p_pa)
        deficit = q_s - vapour / column
        evaporating = deficit > 0.0
        # E(Ts + dT) ~ E0 + E' dT, with d(q_sat)/dT from Bolton's fit; then
        # Cs dT = -L (E0 + E' dT) dt  ->  dT = -L E0 dt / (Cs + L E' dt)
        e0 = np.where(evaporating, coeff * deficit, 0.0)
        e_slope = np.where(evaporating, coeff * q_s * (17.67 * 243.5) / np.square(Ts - 29.65), 0.0)
        dT = -LATENT_HEAT_J_PER_KG * e0 * dt / (Cs + LATENT_HEAT_J_PER_KG * e_slope * dt)
        evap = np.maximum(e0 + e_slope * dT, 0.0)
        # land can't evaporate more than its soil holds
        evap = np.where(land, np.minimum(evap, soil / dt), evap)
        vapour = vapour + evap * dt
        Ts = Ts - LATENT_HEAT_J_PER_KG * evap * dt / Cs
        soil = soil - np.where(land, evap * dt, 0.0)

        excess = np.maximum(vapour - RAIN_RH * vapour_capacity(local_air_temperature(Ta, elevation), p_pa), 0.0)
        rain = excess * (1.0 - np.exp(-dt / RAIN_TIMESCALE_S))  # kg/m^2 this step
        vapour = vapour - rain
        Ta = Ta + LATENT_HEAT_J_PER_KG * rain / C_air
        soil = soil + np.where(land, rain, 0.0)
        runoff = np.maximum(soil - SOIL_CAPACITY_MM, 0.0)
        soil = soil - runoff

        state["temperature"] = Ts
        state["air_temperature"] = Ta
        state["water_vapour"] = vapour
        state["soil_moisture"] = soil
        state["evaporation"] = evap
        state["precipitation"] = rain / dt
        state["runoff"] = runoff / dt
    else:  # no air, no vapour; the soil keeps what it has
        state["water_vapour"] = grid.new_field(0.0)
        state["evaporation"] = grid.new_field(0.0)
        state["precipitation"] = grid.new_field(0.0)
        state["runoff"] = grid.new_field(0.0)

    # 7. horizontal heat transport in the air layer: large-scale eddies (weather systems) mix
    # heat down temperature gradients, modelled as diffusion with diffusivity AIR_DIFFUSIVITY,
    #   C_air A dTa/dt = -div(F),   F = C_air kappa (L/d) (Ta_here - Ta_neighbour) across each edge.
    # Solved implicitly (planet_sim.diffusion: stable at any step, conserves heat exactly) and
    # applied once per TRANSPORT_INTERVAL_S over the whole interval, which is ~4x cheaper than
    # every sub-step and plenty for a process acting over days. The surface feels it through
    # step 5's exchange with the air. Fluxes are kept as W per edge on the grid's edge arrays
    # (east > 0 eastward, north > 0 northward), averaged over the interval.
    p["itcz_lat"] = itcz_latitude(p)
    p["transport_elapsed_s"] = p.get("transport_elapsed_s", 0.0) + dt
    if p["transport_elapsed_s"] >= TRANSPORT_INTERVAL_S * (1.0 - 1e-9):
        interval = p["transport_elapsed_s"]
        p["transport_elapsed_s"] = 0.0
        if p["surface_pressure_bar"] > 0.0:
            solver = state.cache.get("diffusion")
            if solver is None:
                solver = state.cache["diffusion"] = ImplicitDiffusion(grid, PLANET_RADIUS_M)
            C_uniform = float(C_air.flat[0])  # the solver assumes one air heat capacity everywhere
            Ta_new, east, north = solver.step(state["air_temperature"], AIR_DIFFUSIVITY, interval, C_uniform)
            state["air_temperature"] = Ta_new
            state["air_heat_flux_east"] = east
            state["air_heat_flux_north"] = north
            # Water vapour is mixed the same way (its own solver: the factorization is cached
            # per diffusivity). Fluxes in kg/s per edge.
            vsolver = state.cache.get("diffusion_vapour")
            if vsolver is None:
                vsolver = state.cache["diffusion_vapour"] = ImplicitDiffusion(grid, PLANET_RADIUS_M)
            W_new, east, north = vsolver.step(state["water_vapour"], VAPOUR_DIFFUSIVITY, interval, 1.0)
            state["water_vapour"] = W_new
            state["vapour_flux_east"] = east
            state["vapour_flux_north"] = north

            # The prescribed surface winds (surface_wind) carry water vapour both ways, and air
            # heat east-west only, over the same interval. Flux form (planet_sim.advection):
            # conserves both exactly, at any interval. Vapour piles up where the winds converge
            # (the ITCZ, which rains it out) and thins where they diverge (the subtropics). Heat
            # is left out of the north-south part: a converging wind would pile heat up the same
            # way, while in reality the converging air rises and returns aloft -- the
            # equator-to-pole heat the cells carry is left to the mixing above. East-west winds
            # don't converge (u is uniform along a row), so carrying heat that way is safe: it
            # brings ocean air onto west coasts in the westerlies. Fluxes per edge, averaged over
            # the interval: vapour in kg/s, heat in W.
            adv = state.cache.get("advection")
            if adv is None:
                adv = state.cache["advection"] = Advection(grid, PLANET_RADIUS_M)
            u, _ = surface_wind(grid.latlon()[0][:, :1], p["itcz_lat"])
            _, v = surface_wind(grid.lat_edges()[:, None], p["itcz_lat"])
            W_new, east, north = adv.step(state["water_vapour"], u, v, interval)
            state["water_vapour"] = W_new
            state["vapour_wind_flux_east"] = east
            state["vapour_wind_flux_north"] = north
            Ta_new, east, _ = adv.step(state["air_temperature"], u, v, interval, zonal_only=True)
            state["air_temperature"] = Ta_new
            state["air_heat_wind_flux_east"] = east * C_uniform

    # 8. the smoothed surface temperature ice cover follows: an exponential moving average with
    # time constant ICE_RESPONSE_DAYS, updated exactly for any dt. At 10 days the day-night
    # swing reaches it at ~2% of its amplitude, so ice doesn't flicker on and off each day.
    keep = np.exp(-dt / (ICE_RESPONSE_DAYS * SECONDS_PER_DAY))
    Tm = state["temperature_smoothed"]
    state["temperature_smoothed"] = state["temperature"] + keep * (Tm - state["temperature"])
