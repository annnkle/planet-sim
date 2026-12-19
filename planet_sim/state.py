from typing import Optional

import numpy as np

from .cell import Cell
from .grid import Grid
from .terrain import Terrain


class State:
    """Mutable per-tick simulation state: named whole-grid field arrays, kept separate from terrain."""

    def __init__(self, grid: Grid):
        self.grid = grid
        self.fields: dict[str, np.ndarray] = {}
        self.params: dict[str, float] = {}  # scalar global knobs, e.g. solar irradiance -- not per-cell
        self.tick: int = 0
        # Derived arrays that are expensive to rebuild and only change when some inputs do (e.g.
        # per-cell coefficients that depend on params and dt). Owners store a key alongside the
        # value and recompute on mismatch. Not part of the physical state.
        self.cache: dict = {}

    def add_field(self, name: str, fill_value: float = 0.0) -> np.ndarray:
        field = self.grid.new_field(fill_value)
        self.fields[name] = field
        return field

    def __getitem__(self, name: str) -> np.ndarray:
        return self.fields[name]

    def __setitem__(self, name: str, value: np.ndarray) -> None:
        self.fields[name] = value

    def cell(self, i: int, j: int, terrain: Optional[Terrain] = None) -> Cell:
        """A read/write view of position (i, j) across this state's fields plus terrain's, if given."""
        arrays = {**(terrain.arrays if terrain is not None else {}), **self.fields}
        return Cell(arrays, i, j)
