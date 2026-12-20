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
GRAVITY = 9.81  # m/s^2
CP_AIR = 1004.0  # J/(kg K), specific heat of dry air at constant pressure
PA_PER_BAR = 1.0e5


def update_air_heat_capacity(grid: Grid, state: State) -> None:
    """state["air_heat_capacity"], J/(m^2 K): heat needed to warm a tile's whole air column by 1 K.

    The column's mass per m^2 is surface pressure / g (hydrostatic: the weight of the air above
    is what the pressure holds up), so C_air = cp * p / g -- about 1.04e7 at 1.013 bar, ~50x the
    land value. Uniform for now; becomes per-tile once surface pressure varies (e.g. with
    elevation). Called from step() too, so the pressure slider takes effect immediately.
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
# this model (eps = 0.79, close to the textbook one-layer 0.78), with the sensible heat
# exchange, lapse-rate offset and sea-ice albedo below (mean albedo ~0.20, sea ice on ~14% of
# the surface vs Earth's ~7%: with no heat transport between tiles, polar seas freeze more).
# Recalibrate if the constants below change.
TAU_EARTH = 1.556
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
    # how fast the subsolar point sweeps in longitude, per second of sim time (dt is in seconds)
    state.params["rotation_deg_per_s"] = 360.0 / SECONDS_PER_DAY
    # J / (m^2 K): land's is a thin, poorly-mixed thermal skin; water's is a much deeper,
    # turbulently-mixed layer -- placeholders, refine as more mechanisms get added.
    state["heat_capacity"] = np.where(terrain.land_mask, 2.0e5, 4.2e7)  # surface; the air's is below
    update_air_heat_capacity(grid, state)

    return terrain, state


def step(grid: Grid, terrain: Terrain, state: State, dt: float) -> None:
    """One physics tick: no atmosphere, so nothing moves between cells -- Grid.roll_x /
    Grid.divergence aren't needed for this milestone, every cell updates independently.
    """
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
    eps = greenhouse_emissivity(p)
    p["greenhouse_emissivity"] = eps
    Ts = state["temperature"]
    Ta = state["air_temperature"]
    T_top = np.maximum(Ta - LAPSE_OFFSET_K, 0.0)  # temperature the air radiates to space at
    surface_emit = STEFAN_BOLTZMANN * np.square(np.square(Ts))  # sigma Ts^4 (T^4 as squares: ~15x faster)
    air_down = eps * STEFAN_BOLTZMANN * np.square(np.square(Ta))  # to the surface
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
    state["air_temperature"] = np.where(air_rate > 1.0, Ts * 2.0**-0.25, stepped)

    # 5. sensible heat: direct ground<->air exchange (conduction + convection), H = k (Ts - Ta),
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
        D = Ts - Ta
        dD = D - D * decay  # how much the gap closes this step
        # Equivalent to Ts_new = (Cs Ts + Ca Ta + Ca D_new) / (Cs + Ca): conserves Cs*Ts + Ca*Ta.
        Ts_new = Ts - w * dD
        state["sensible_heat_flux"] = flux_coeff * dD  # mean H over this step, W/m^2
        state["temperature"] = Ts_new
        state["air_temperature"] = Ts_new - (D - dD)
    else:
        state["sensible_heat_flux"] = grid.new_field(0.0)

    # 6. the smoothed surface temperature ice cover follows: an exponential moving average with
    # time constant ICE_RESPONSE_DAYS, updated exactly for any dt. At 10 days the day-night
    # swing reaches it at ~2% of its amplitude, so ice doesn't flicker on and off each day.
    keep = np.exp(-dt / (ICE_RESPONSE_DAYS * SECONDS_PER_DAY))
    Tm = state["temperature_smoothed"]
    state["temperature_smoothed"] = state["temperature"] + keep * (Tm - state["temperature"])
