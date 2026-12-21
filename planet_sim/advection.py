"""Conservative advection of a per-area quantity (e.g. kg/m^2 of water vapour) by a wind that
varies with latitude only: an east-west speed u per row and a north-south speed v per row
boundary. Both sweeps are written in flux form on the grid's edge arrays, so the area-weighted
total is conserved exactly (to rounding) and Grid.divergence of the returned fluxes reproduces
the change.

East-west: u is uniform along each row, so over dt a row's contents are just shifted by
s = u dt / dx cells -- many cells near the poles, where dx is tiny. The shift is done exactly as
an integer roll plus a linear split of the fractional part (a conservative semi-Lagrangian
step), which is stable and keeps values non-negative for any u and dt.

North-south: first-order upwind fluxes, F = v * length * (value of the upwind cell), with the
step split into sub-steps so no cell loses more than half of what it holds (positive, stable).
v is not divergence-free (winds converge into a rain belt), so values pile up where the wind
converges and thin out where it diverges -- which is the point.

Sign convention (same as Grid): east flux > 0 eastward, north flux > 0 northward, both the
amount crossing the edge per second (quantity units * m^2 / s, e.g. kg/s for kg/m^2).
"""
import numpy as np

from planet_sim.grid import Grid

MAX_OUTFLOW_FRACTION = 0.5  # per sub-step, of a cell's content, in the north-south sweep


class Advection:
    def __init__(self, grid: Grid, radius: float):
        self.grid = grid
        self.area = grid.cell_area(radius)  # (H, 1)
        self.east_length, self.dx = grid.east_edges(radius)  # (H, 1)
        self.north_length, _ = grid.north_edges(radius)  # (H+1, 1), 0 at the poles
        W = grid.width
        self._cols = np.arange(W)[None, :]

    def step(self, q: np.ndarray, u: np.ndarray, v: np.ndarray, dt: float, zonal_only: bool = False):
        """Advect q (H, W) for dt seconds by u (H, 1) m/s at row centres and v (H+1, 1) m/s at
        row boundaries (ignored at the two pole boundaries). Returns (q_new, east_flux,
        north_flux), fluxes averaged over dt. zonal_only skips the north-south sweep."""
        g = self.grid
        q, east = self._zonal(q, u, dt)
        north = g.new_north_flux()
        if not zonal_only:
            q, north = self._meridional(q, v, dt)
        return q, east, north

    def step2d(self, q: np.ndarray, u: np.ndarray, v: np.ndarray, dt: float):
        """Advect q (H, W) by a wind that varies in both directions: u (H, W) on east edges, v
        (H+1, W) on north edges (m/s). The row-mean of u is applied as the exact shift of
        _zonal; what's left of u (u - row mean) by first-order upwind fluxes, sub-stepped so no
        cell loses more than MAX_OUTFLOW_FRACTION of its content per sub-step; then v as in
        _meridional. Lie splitting, all in flux form: conserves q exactly. Returns (q_new,
        east_flux, north_flux), fluxes averaged over dt."""
        g = self.grid
        u_mean = u.mean(axis=1, keepdims=True)
        q, east = self._zonal(q, u_mean, dt)
        q, east_dev = self._zonal_upwind(q, u - u_mean, dt)
        q, north = self._meridional(q, v, dt)
        return q, east + east_dev, north

    def _zonal_upwind(self, q, u, dt):
        uL = u * self.east_length  # m^2/s through each east edge
        out_rate = (np.maximum(uL, 0.0) + np.maximum(-np.roll(uL, 1, axis=1), 0.0)) / self.area
        n_sub = max(1, int(np.ceil(out_rate.max() * dt / MAX_OUTFLOW_FRACTION)))
        h = dt / n_sub
        pos, neg = np.maximum(uL, 0.0), np.minimum(uL, 0.0)
        h_over_area = h / self.area
        total = np.zeros_like(q)
        for _ in range(n_sub):
            flux = pos * q + neg * np.roll(q, -1, axis=1)  # upwind: this cell when eastward
            q = q - h_over_area * (flux - np.roll(flux, 1, axis=1))
            total += flux
        return q, total / n_sub

    def _zonal(self, q, u, dt):
        """Shift each row by s = u dt / dx cells. With |s| = n + f (n whole cells), the shifted
        row is q_new[j] = (1 - f) q[j - n] + f q[j - n - 1] for s > 0 (mirrored for s < 0).
        The amount crossing the east edge of cell j over dt is then fixed by
        F[j] - F[j-1] = q[j] - q_new[j] once F is known at one edge; at the last column it is
        the n cells just upwind of that edge plus a fraction f of the next one."""
        H, W = q.shape
        s = (u * dt / self.dx)[:, 0]  # (H,) cells per dt, may be large near the poles
        s = np.where(np.isfinite(s), s, 0.0)
        # A whole turn around the row moves nothing net, but carries the whole row's contents
        # across every edge once; count that in the flux and shift by the remainder.
        turns = np.trunc(s / W)
        s = s - turns * W
        a = np.abs(s)
        n = np.floor(a).astype(int)
        f = (a - n)[:, None]
        sgn = np.where(s >= 0.0, 1, -1)
        rows = np.arange(H)
        base = (rows * W)[:, None]
        flat = q.ravel()
        idx0 = (self._cols - (sgn * n)[:, None]) % W
        q0 = flat[base + idx0]
        q1 = flat[base + np.where(sgn[:, None] > 0, idx0 - 1, idx0 + 1) % W]
        q_new = (1.0 - f) * q0 + f * q1

        P = np.concatenate([np.zeros((H, 1)), np.cumsum(q, axis=1)], axis=1)  # P[:, k] = sum q[:, :k]
        total = P[:, -1]
        # flux through the east edge of the last column (between W-1 and 0), per-area units
        c_east = total - P[rows, W - n] + f[:, 0] * q[rows, (W - 1 - n) % W]  # cells W-n..W-1, f of W-1-n
        c_west = -(P[rows, n] + f[:, 0] * q[rows, n % W])  # cells 0..n-1, f of cell n
        c = np.where(sgn > 0, c_east, c_west)
        crossing = c[:, None] + np.cumsum(q - q_new, axis=1)
        crossing = crossing + (turns * total)[:, None]
        return q_new, crossing * self.area / dt

    def _meridional(self, q, v, dt):
        g = self.grid
        vL = np.zeros(np.broadcast_shapes(v.shape, self.north_length.shape))  # (H+1, 1) or (H+1, W)
        vL[1:-1] = v[1:-1] * self.north_length[1:-1]  # m^2/s through each boundary; 0 at the poles
        # worst-case outflow rate as a fraction of content per second
        out_rate = (np.maximum(vL[1:], 0.0) + np.maximum(-vL[:-1], 0.0)) / self.area
        n_sub = max(1, int(np.ceil(out_rate.max() * dt / MAX_OUTFLOW_FRACTION)))
        h = dt / n_sub
        up = np.maximum(vL[1:-1], 0.0)  # inner boundaries only; the pole ones carry nothing
        down = np.minimum(vL[1:-1], 0.0)
        h_over_area = h / self.area
        total = g.new_north_flux()
        flux = g.new_north_flux()
        for _ in range(n_sub):
            flux[1:-1] = up * q[:-1] + down * q[1:]  # upwind: the row below when northward
            q = q - h_over_area * (flux[1:] - flux[:-1])
            total += flux
        return q, total / n_sub
