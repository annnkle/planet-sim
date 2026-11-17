import csv
from pathlib import Path

import numpy as np


class PngDumper:
    """Dumps one PNG per field per tick, via matplotlib (imported lazily so numpy-only use stays light)."""

    def __init__(self, out_dir: str = "output/frames"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def dump(self, name: str, field: np.ndarray, tick: int) -> Path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        path = self.out_dir / f"{name}_{tick:06d}.png"
        fig, ax = plt.subplots()
        im = ax.imshow(field, origin="lower")
        fig.colorbar(im, ax=ax)
        ax.set_title(f"{name} @ tick {tick}")
        fig.savefig(path)
        plt.close(fig)
        return path


class CsvProbe:
    """Logs one CSV row per tick for a fixed set of (row, col) probe points on one field."""

    def __init__(self, name: str, points: dict[str, tuple[int, int]], out_dir: str = "output/probes"):
        self.name = name
        self.points = points
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / f"{name}.csv"
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(["tick", *self.points.keys()])

    def log(self, field: np.ndarray, tick: int) -> None:
        row = [tick] + [field[i, j] for (i, j) in self.points.values()]
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow(row)
