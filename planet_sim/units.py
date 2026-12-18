"""Temperature unit conversion for display. Fields keep their native unit (the sim works in K,
the Berkeley Earth data in C); only labels and readouts are converted."""

import numpy as np

UNITS = ("K", "C", "F")
SYMBOL = {"K": "K", "C": "°C", "F": "°F"}

# value_in_unit = value_in_K * SCALE[unit] + OFFSET[unit]
_SCALE = {"K": 1.0, "C": 1.0, "F": 9.0 / 5.0}
_OFFSET = {"K": 0.0, "C": -273.15, "F": -459.67}


def convert(value, from_unit: str, to_unit: str, difference: bool = False):
    """Convert a temperature (or, with difference=True, a temperature difference such as an
    anomaly, which scales but doesn't shift) between K, C and F. Works on scalars and arrays."""
    kelvin = value / _SCALE[from_unit]
    if not difference:
        kelvin = (value - _OFFSET[from_unit]) / _SCALE[from_unit]
    out = kelvin * _SCALE[to_unit]
    return out if difference else out + _OFFSET[to_unit]


def format_temp(value, native_unit: str, display_unit: str, difference: bool = False, digits: int = 1) -> str:
    """e.g. '288.0 K', '14.9 °C', '+2.3 °F' (differences always carry a sign)."""
    v = convert(value, native_unit, display_unit, difference)
    sign = "+" if difference else ""
    return f"{v:{sign}.{digits}f} {SYMBOL[display_unit]}"


def legend_ticks(native_lo: float, native_hi: float, native_unit: str, display_unit: str,
                 difference: bool = False, max_ticks: int = 6) -> list:
    """Round-numbered ticks in the display unit for a color scale spanning [native_lo, native_hi]
    in the native unit. Returns [(native_value, label), ...]: the native value places the tick on
    the color bar, the label reads in the display unit."""
    lo = convert(native_lo, native_unit, display_unit, difference)
    hi = convert(native_hi, native_unit, display_unit, difference)
    # finest round step (1, 2, 2.5, 5 x 10^n) that keeps the tick count within max_ticks
    mag = 10.0 ** np.floor(np.log10((hi - lo) / max_ticks))
    count = lambda s: int(np.floor(hi / s + 1e-9) - np.ceil(lo / s - 1e-9)) + 1
    step = next(s for s in (m * mag * k for k in (1, 10, 100) for m in (1, 2, 2.5, 5)) if count(s) <= max_ticks)
    first = np.ceil(lo / step - 1e-9) * step
    ticks = []
    for v in np.arange(first, hi + step * 1e-9, step):
        v = 0.0 if abs(v) < step * 1e-9 else float(v)
        label = f"{v:+g}" if difference and v else f"{v:g}"
        ticks.append((float(convert(v, display_unit, native_unit, difference)), label))
    return ticks
