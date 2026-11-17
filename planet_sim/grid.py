import numpy as np


class Grid:
    """Lat/lon grid: rows go south pole (0) -> north pole (height-1), columns wrap in longitude."""

    def __init__(self, width: int = 180, height: int = 90):
        self.width = width
        self.height = height

    def shape(self):
        return (self.height, self.width)

    def roll_x(self, field: np.ndarray, shift: int = 1) -> np.ndarray:
        """Wrap a field in longitude. shift>0 moves values eastward."""
        return np.roll(field, shift, axis=1)

    def new_field(self, fill_value: float = 0.0) -> np.ndarray:
        return np.full(self.shape(), fill_value, dtype=float)

    def latlon(self):
        """Cell-center latitude/longitude in degrees, each shape (H, W): row 0 = south pole
        (lat -90), column 0 = lon -180. Same convention used by Terrain.from_earth."""
        lat = np.linspace(-90.0, 90.0, self.height)
        lon = np.linspace(-180.0, 180.0, self.width, endpoint=False)
        return np.meshgrid(lat, lon, indexing="ij")

    def new_east_flux(self, fill_value: float = 0.0) -> np.ndarray:
        """Flux crossing east-west cell boundaries, shape (H, W).

        east_flux[i, j] = flux across the boundary between cell (i, j) and its
        eastward neighbor (i, (j+1) % W). Positive = flowing eastward.
        No poles/edges to zero out here since longitude wraps.
        """
        return np.full(self.shape(), fill_value, dtype=float)

    def new_north_flux(self, fill_value: float = 0.0) -> np.ndarray:
        """Flux crossing north-south cell boundaries, shape (H+1, W).

        north_flux[i, j] = flux across the boundary between row i-1 (south
        neighbor) and row i (north neighbor), positive = flowing northward.
        Row index 0 is the boundary below the south pole, row index H is the
        boundary above the north pole; both are forced to zero (zero-flux
        poles) by zero_flux_poles().
        """
        return np.full((self.height + 1, self.width), fill_value, dtype=float)

    def zero_flux_poles(self, north_flux: np.ndarray) -> np.ndarray:
        """Enforce zero-flux boundary at both poles, in place. Returns the array."""
        north_flux[0, :] = 0.0
        north_flux[-1, :] = 0.0
        return north_flux

    def divergence(self, east_flux: np.ndarray, north_flux: np.ndarray) -> np.ndarray:
        """Net outflow per cell from east/north edge flux arrays, shape (H, W).

        West flux into a cell is the east flux of its western neighbor
        (west_flux[i,j] = east_flux[i, (j-1) % W]); south flux into a cell is
        north_flux[i, :], since north_flux is already indexed by the lower
        cell-boundary row.
        """
        west_flux = self.roll_x(east_flux, shift=1)
        out_x = east_flux - west_flux
        out_y = north_flux[1:, :] - north_flux[:-1, :]
        return out_x + out_y
