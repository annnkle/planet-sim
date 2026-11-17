from pathlib import Path

import numpy as np

from planet_sim.grid import Grid

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "berkeley_earth" / "Land_and_Ocean_LatLong1.nc"


class BerkeleyEarthTemperature:
    """Monthly land+ocean surface temperature, regridded onto a Grid, in three layers:

      anomaly  -- deviation from the 1951-1980 monthly climatology, degrees C
      baseline -- the 1951-1980 monthly climatology itself, degrees C
      nominal  -- baseline + anomaly, degrees C: this source's best estimate of the actual
                  absolute temperature for that year/month

    Source: Berkeley Earth, https://berkeleyearth.org/data/, 1 degree lat/lon grid, monthly,
    1850-present (this file's last complete year is checked at load time). Not bundled with the
    repo -- download separately into data/berkeley_earth/.
    """

    def __init__(self, path: Path = DEFAULT_PATH):
        import netCDF4 as nc

        if not Path(path).exists():
            raise FileNotFoundError(
                f"{path} not found. Download it from "
                "https://berkeley-earth-temperature.s3.us-west-1.amazonaws.com/Global/Gridded/Land_and_Ocean_LatLong1.nc "
                "(~433 MiB) into data/berkeley_earth/."
            )
        self._ds = nc.Dataset(path)
        self._src_lat = self._ds.variables["latitude"][:].data  # -89.5 .. 89.5, step 1
        self._src_lon = self._ds.variables["longitude"][:].data  # -179.5 .. 179.5, step 1
        time = self._ds.variables["time"][:].data
        self.year_min = int(np.floor(time[0]))
        self.year_max = int(np.floor(time[-1]))

    def _regrid_indices(self, grid: Grid):
        """Nearest-neighbor source (row, col) for each of this grid's cell centers.

        Source is a uniform 1 degree grid, so nearest-neighbor is a direct round -- no need for a
        general interpolator. Same lat/lon convention as Grid/Terrain.from_earth: row 0 = south
        pole, column 0 = longitude -180.
        """
        lat = np.linspace(-90.0, 90.0, grid.height)
        lon = np.linspace(-180.0, 180.0, grid.width, endpoint=False)
        row = np.clip(np.round(lat - self._src_lat[0]).astype(int), 0, len(self._src_lat) - 1)
        col = np.round(lon - self._src_lon[0]).astype(int) % len(self._src_lon)
        return np.meshgrid(row, col, indexing="ij")  # each (H, W)

    def _time_index(self, year: int, month: int) -> int:
        if not (self.year_min <= year <= self.year_max):
            raise ValueError(f"year {year} outside available range [{self.year_min}, {self.year_max}]")
        if not (1 <= month <= 12):
            raise ValueError(f"month must be 1-12, got {month}")
        return (year - self.year_min) * 12 + (month - 1)

    def baseline(self, grid: Grid, month: int) -> np.ndarray:
        row, col = self._regrid_indices(grid)
        return np.asarray(self._ds.variables["climatology"][month - 1])[row, col]

    def anomaly(self, grid: Grid, year: int, month: int) -> np.ndarray:
        row, col = self._regrid_indices(grid)
        t = self._time_index(year, month)
        return np.asarray(self._ds.variables["temperature"][t])[row, col]

    def nominal(self, grid: Grid, year: int, month: int) -> np.ndarray:
        return self.baseline(grid, month) + self.anomaly(grid, year, month)

    def layers(self, grid: Grid, year: int, month: int) -> dict:
        """All three fields for one (year, month) query, sharing one regrid + one baseline read."""
        row, col = self._regrid_indices(grid)
        t = self._time_index(year, month)
        baseline = np.asarray(self._ds.variables["climatology"][month - 1])[row, col]
        anomaly = np.asarray(self._ds.variables["temperature"][t])[row, col]
        return {"anomaly": anomaly, "baseline": baseline, "nominal": baseline + anomaly}
