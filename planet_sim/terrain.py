from pathlib import Path

import numpy as np

from .grid import Grid

# Elevation source: NOAA ETOPO1 (1 arc-minute global relief, ice-sheet surface), every 30th point
# (0.5 deg), served by NOAA's ERDDAP. Downloaded once into data/ (git-ignored):
#   curl -o data/elevation/etopo_0.5deg.nc \
#     'https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude%5B(-90.0):30:(90.0)%5D%5B(-180.0):30:(180.0)%5D'
ELEVATION_SOURCE = "NOAA ETOPO1 ice surface, 0.5 deg subsample, via coastwatch.pfeg.noaa.gov ERDDAP"
ELEVATION_PATH = Path(__file__).resolve().parent.parent / "data" / "elevation" / "etopo_0.5deg.nc"


def block_mean_elevation(grid: Grid, path) -> np.ndarray:
    """Area-weighted mean of max(altitude, 0) over the source points that fall in each tile
    (assigned like Grid.cell_at), (H, W) in metres."""
    import netCDF4

    with netCDF4.Dataset(path) as d:
        lat = np.asarray(d["latitude"][:], dtype=float)
        lon = np.asarray(d["longitude"][:], dtype=float)
        z = np.asarray(d["altitude"][:], dtype=float)
    keep = lon < 180.0  # lon 180 repeats lon -180
    lon, z = lon[keep], z[:, keep]
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    H, W = grid.shape()
    row = np.clip(np.round((LAT + 90.0) * (H - 1) / 180.0), 0, H - 1).astype(int)
    col = np.round((LON + 180.0) * W / 360.0).astype(int) % W
    weight = np.cos(np.radians(LAT))
    weight[np.abs(LAT) == 90.0] = 1e-6  # the poles are points, but keep them in their tile
    cell = (row * W + col).ravel()
    total = np.bincount(cell, weights=(weight * np.maximum(z, 0.0)).ravel(), minlength=H * W)
    norm = np.bincount(cell, weights=weight.ravel(), minlength=H * W)
    return (total / np.maximum(norm, 1e-30)).reshape(H, W)


class Terrain:
    """Static per-tile terrain: land/water mask and elevation. Not mutated during a sim run."""

    def __init__(self, land_mask: np.ndarray, elevation: np.ndarray):
        self.land_mask = land_mask
        self.elevation = elevation

    @classmethod
    def flat_placeholder(cls, grid: Grid, land: bool = False, elevation: float = 0.0) -> "Terrain":
        """All-water (or all-land) flat terrain, for exercising the pipeline before real data exists."""
        land_mask = np.full(grid.shape(), land, dtype=bool)
        elev = grid.new_field(elevation)
        return cls(land_mask, elev)

    @classmethod
    def from_earth(cls, grid: Grid, elevation_path: Path = ELEVATION_PATH) -> "Terrain":
        """Earth's land/water mask, sampled at this grid's cell centres, and elevation.

        Row 0 = south pole (lat -90), column 0 = lon -180, matching Grid/build_sphere_mesh's
        convention. The mask uses the global_land_mask package's bundled coastline data. Elevation
        (m above sea level, land tiles only; water is 0) is the area-weighted mean over each tile
        of NOAA's ETOPO1 ice-sheet surface, subsampled to 0.5 deg (see ELEVATION_SOURCE), with sea
        floor and land below sea level counted as 0. Flat (all 0) if that file isn't there.
        """
        from global_land_mask import globe

        lat_grid, lon_grid = grid.latlon()
        land_mask = globe.is_land(lat_grid, lon_grid)
        elev = grid.new_field(0.0)
        if Path(elevation_path).exists():
            elev = np.where(land_mask, block_mean_elevation(grid, elevation_path), 0.0)
        return cls(land_mask, elev)

    @property
    def arrays(self) -> dict:
        return {"land_mask": self.land_mask, "elevation": self.elevation}
