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

    def cell_at(self, lat: float, lon: float) -> tuple:
        """(row, col) of the cell whose center (per latlon()) is nearest to lat/lon in degrees.
        Inverse of latlon(): rows are spaced 180/(H-1) apart from -90, columns 360/W apart from -180
        and wrap, so lon 179.5 and -180.5 both resolve correctly."""
        row = int(np.clip(np.round((lat + 90.0) * (self.height - 1) / 180.0), 0, self.height - 1))
        col = int(np.round((lon + 180.0) * self.width / 360.0)) % self.width
        return row, col

    def cell_bounds(self, row: int, col: int) -> tuple:
        """(lat_lo, lat_hi, lon_lo, lon_hi) in degrees of the area cell_at() assigns to (row, col).
        Latitude is clipped to [-90, 90], so pole rows are half-height."""
        dlat = 180.0 / (self.height - 1)
        dlon = 360.0 / self.width
        lat_c = -90.0 + row * dlat
        lon_c = -180.0 + col * dlon
        return (
            max(lat_c - dlat / 2, -90.0),
            min(lat_c + dlat / 2, 90.0),
            lon_c - dlon / 2,
            lon_c + dlon / 2,
        )

    # --- geometry on a sphere of the given radius (metres) ----------------------------------
    # Every quantity depends on latitude only, so each is returned per row, shaped (H, 1) or
    # (H+1, 1), and broadcasts against (H, W) / (H+1, W) arrays. Cells follow cell_bounds():
    # rows are 180/(H-1) deg apart, so the two pole rows are half-height wedges around the pole.

    def lat_edges(self) -> np.ndarray:
        """Latitudes (deg) of the H+1 row boundaries, south to north: -90, then halfway between
        consecutive row centers, then 90."""
        dlat = 180.0 / (self.height - 1)
        inner = -90.0 + dlat * (np.arange(1, self.height) - 0.5)
        return np.concatenate(([-90.0], inner, [90.0]))

    def cell_area(self, radius: float) -> np.ndarray:
        """Area of each row's cells, m^2, (H, 1). Sums to 4 pi R^2 over the grid."""
        s = np.sin(np.radians(self.lat_edges()))
        dlon = 2.0 * np.pi / self.width
        return (radius**2 * dlon * (s[1:] - s[:-1]))[:, None]

    def east_edges(self, radius: float) -> tuple:
        """(length, distance) of each row's east-west boundaries, m, each (H, 1): length of the
        boundary between a cell and its east neighbour (a meridian segment), and the distance
        between their centres along the parallel. The distance uses the row's mean cos(lat),
        not cos at its centre -- at the pole rows that is 0 while the wedges' centres are not."""
        lat = np.radians(self.lat_edges())
        dlon = 2.0 * np.pi / self.width
        length = radius * (lat[1:] - lat[:-1])
        mean_cos = (np.sin(lat[1:]) - np.sin(lat[:-1])) / (lat[1:] - lat[:-1])
        return length[:, None], (radius * dlon * mean_cos)[:, None]

    def north_edges(self, radius: float) -> tuple:
        """(length, distance) of the H+1 north-south boundaries, m, each (H+1, 1), indexed like
        new_north_flux (row i = boundary between rows i-1 and i): length of the parallel segment
        and the distance between the two row centres along the meridian. Both are 0 at the pole
        boundaries (rows 0 and H), which have no cell on one side."""
        lat = np.radians(self.lat_edges())
        dlon = 2.0 * np.pi / self.width
        dlat = np.radians(180.0 / (self.height - 1))
        length = radius * dlon * np.cos(lat)
        distance = np.full(self.height + 1, radius * dlat)
        length[[0, -1]] = 0.0
        distance[[0, -1]] = 0.0
        return length[:, None], distance[:, None]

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
