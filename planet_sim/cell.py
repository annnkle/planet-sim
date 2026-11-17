class Cell:
    """Read/write view onto one (i, j) grid position across a set of whole-grid arrays.

    Backed directly by the arrays State/Terrain already hold -- getting/setting an attribute
    reads or writes into those arrays in place, nothing is copied. Meant for one-off access
    (inspecting a tile, a click handler, a debug probe), not for looping over the grid: a
    Python loop over Cells is exactly the per-object overhead the array layout exists to avoid.
    """

    __slots__ = ("_arrays", "_i", "_j")

    def __init__(self, arrays: dict, i: int, j: int):
        object.__setattr__(self, "_arrays", arrays)
        object.__setattr__(self, "_i", i)
        object.__setattr__(self, "_j", j)

    def __getattr__(self, name):
        try:
            return self._arrays[name][self._i, self._j]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        if name not in self._arrays:
            raise AttributeError(f"no such field: {name!r}")
        self._arrays[name][self._i, self._j] = value

    def __repr__(self):
        fields = ", ".join(f"{k}={v[self._i, self._j]!r}" for k, v in self._arrays.items())
        return f"Cell(i={self._i}, j={self._j}, {fields})"
