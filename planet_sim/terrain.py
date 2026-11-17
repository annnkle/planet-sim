import numpy as np

from .grid import Grid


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
    def from_earth(cls, grid: Grid) -> "Terrain":
        """Real land/water mask sampled from Earth at this grid's cell centers (elevation stays flat).

        Row 0 = south pole (lat -90), column 0 = lon -180, matching Grid/build_sphere_mesh's
        convention. Uses the global_land_mask package's bundled coastline data -- no network call.
        """
        from global_land_mask import globe

        lat_grid, lon_grid = grid.latlon()
        land_mask = globe.is_land(lat_grid, lon_grid)
        elev = grid.new_field(0.0)
        return cls(land_mask, elev)

    @property
    def arrays(self) -> dict:
        return {"land_mask": self.land_mask, "elevation": self.elevation}
