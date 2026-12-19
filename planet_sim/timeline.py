"""A recording of a run: one frame per tick (month), for scrubbing back and forth, resuming from
any recorded frame, and saving to / loading from disk. GL-free.

Each frame holds a float32 copy of a chosen set of state fields, the state's scalar params and its
tick. float32 halves the memory: a 90x180 field is ~65 KB per frame, so three fields cost ~2.3 MB
per simulated year. Resuming from a frame therefore rounds the restored fields to float32 (an error
of ~1e-5 K at 300 K) -- callers that are already at the frame should keep their state instead.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .state import State


@dataclass(frozen=True)
class Frame:
    tick: int
    fields: dict  # name -> float32 (H, W) array, read-only
    params: dict  # name -> float, a copy of state.params at the time


class Timeline:
    def __init__(self, field_names: tuple):
        self.field_names = tuple(field_names)
        self.frames: list[Frame] = []

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> Frame:
        return self.frames[i]

    def record(self, state: State) -> Frame:
        """Append a frame copied from state's current fields, params and tick."""
        fields = {}
        for name in self.field_names:
            a = state[name].astype(np.float32)  # always a copy
            a.flags.writeable = False
            fields[name] = a
        frame = Frame(state.tick, fields, dict(state.params))
        self.frames.append(frame)
        return frame

    def truncate(self, n: int) -> int:
        """Keep the first n frames, drop the rest. Returns how many were dropped."""
        dropped = max(0, len(self.frames) - n)
        del self.frames[n:]
        return dropped

    def restore(self, i: int, state: State) -> None:
        """Put state back to frame i: its fields (as float64), params and tick. Params the frame
        doesn't have (e.g. ones a model adds later) are left as they are."""
        frame = self.frames[i]
        for name, a in frame.fields.items():
            state[name] = a.astype(np.float64)
        state.params.update(frame.params)
        state.tick = frame.tick

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for f in self.frames for a in f.fields.values())

    # --- disk ---------------------------------------------------------------------------------
    # One .npz: field_<name> stacks every frame, (n, H, W) float32; ticks (n,); params as a
    # (n, k) float64 table with param_names (k,), NaN where a frame lacks a param.

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = sorted({k for f in self.frames for k in f.params})
        table = np.full((len(self.frames), len(names)), np.nan)
        for r, f in enumerate(self.frames):
            for c, k in enumerate(names):
                if k in f.params:
                    table[r, c] = f.params[k]
        arrays = {f"field_{n}": np.stack([f.fields[n] for f in self.frames]) for n in self.field_names}
        np.savez_compressed(
            path,
            ticks=np.array([f.tick for f in self.frames], dtype=np.int64),
            param_names=np.array(names),
            params=table,
            **arrays,
        )
        return path

    @classmethod
    def load(cls, path, shape: tuple) -> "Timeline":
        """Read a save()d timeline. shape is the grid's (H, W); a file from another grid size is
        refused with ValueError rather than half-working."""
        with np.load(Path(path)) as data:
            field_keys = [k for k in data.files if k.startswith("field_")]
            stacks = {k[len("field_"):]: data[k] for k in field_keys}
            for name, s in stacks.items():
                if s.shape[1:] != tuple(shape):
                    raise ValueError(f"{name} is {s.shape[1:]}, this grid is {tuple(shape)}")
            names = [str(n) for n in data["param_names"]]
            table, ticks = data["params"], data["ticks"]
        timeline = cls(tuple(stacks))
        for r, tick in enumerate(ticks):
            fields = {}
            for name, s in stacks.items():
                a = np.array(s[r], dtype=np.float32)
                a.flags.writeable = False
                fields[name] = a
            params = {k: float(v) for k, v in zip(names, table[r]) if not np.isnan(v)}
            timeline.frames.append(Frame(int(tick), fields, params))
        return timeline
