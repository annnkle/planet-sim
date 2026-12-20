"""Implicit (backward Euler) diffusion on the lat/lon grid, NumPy only.

Solves, per cell of area A,

    A dT/dt = - sum over its four edges of  g_e (T_cell - T_neighbour),   g_e = kappa * L_e / d_e

(kappa in m^2/s, L_e the edge length, d_e the centre-to-centre distance), i.e. a heat flux
across each edge of  F_e = C * g_e * (T_cell - T_neighbour)  watts for a uniform heat capacity C
(J/m^2/K). Fluxes are reported on the grid's edge arrays with its sign convention: east_flux > 0
flows east, north_flux > 0 flows north, north_flux is zero at both poles.

Why implicit: an explicit step needs dt * sum(g_e) / A well under 1 in every cell. The pole rows
are wedges whose east-west centre distance is ~2 km on a 2-deg grid, which puts them thousands
of times over the limit at a 6 h step; even at the equator, kappa ~ 1e6 m^2/s is over it.
Backward Euler is stable for any dt and still conserves sum(A*T) exactly.

How: operator splitting, one implicit sweep per direction (Lie splitting, first order in dt).
  * east-west: along a row every coefficient is the same and longitude wraps, so the system is
    circulant and an FFT along the row solves it exactly;
  * north-south: per column a tridiagonal system (zero flux at the poles), the same for every
    column, solved with a precomputed Thomas (LU) factorization, vectorized across columns.
The factorizations are cached until kappa or dt changes.

Assumes C is uniform (it then cancels from the temperature update); a C that varies between cells
would need per-column tridiagonals and breaks the FFT's constant-coefficient rows.
"""

import numpy as np

from .grid import Grid


class ImplicitDiffusion:
    def __init__(self, grid: Grid, radius: float):
        self.grid = grid
        self.area = grid.cell_area(radius)  # (H, 1)
        self._east_len, self._east_dist = grid.east_edges(radius)  # (H, 1)
        self._north_len, self._north_dist = grid.north_edges(radius)  # (H+1, 1)
        self._key = None

    def _prepare(self, kappa: float, dt: float) -> None:
        if self._key == (kappa, dt):
            return
        H, W = self.grid.shape()
        # conductances, m^2/s
        self.g_east = kappa * self._east_len / self._east_dist  # (H, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            g_north = kappa * self._north_len / self._north_dist  # (H+1, 1)
        g_north[[0, -1]] = 0.0  # pole boundaries: no neighbour, no flux
        self.g_north = g_north

        # east-west: T'_j (1 + 2r) - r (T'_{j-1} + T'_{j+1}) = T_j, r = dt g / A; in Fourier space
        # mode k is divided by 1 + 2r (1 - cos(2 pi k / W)).
        r = dt * self.g_east / self.area  # (H, 1)
        k = np.arange(W // 2 + 1)
        self._fft_denominator = 1.0 + 2.0 * r * (1.0 - np.cos(2.0 * np.pi * k / W))  # (H, W//2+1)

        # north-south, per column: (A_i + dt (gN_i + gN_{i+1})) T'_i - dt gN_i T'_{i-1}
        # - dt gN_{i+1} T'_{i+1} = A_i T_i. Thomas factorization of that tridiagonal.
        a = self.area[:, 0]
        gn = self.g_north[:, 0]
        diag = a + dt * (gn[:-1] + gn[1:])
        lower = -dt * gn[:-1]  # coefficient on T'_{i-1} (row 0: 0)
        upper = -dt * gn[1:]  # coefficient on T'_{i+1} (row H-1: 0)
        c_prime = np.zeros(H)
        denom = np.zeros(H)
        denom[0] = diag[0]
        c_prime[0] = upper[0] / denom[0]
        for i in range(1, H):
            denom[i] = diag[i] - lower[i] * c_prime[i - 1]
            c_prime[i] = upper[i] / denom[i]
        self._lower, self._c_prime, self._denom = lower, c_prime, denom
        self._key = (kappa, dt)

    def step(self, T: np.ndarray, kappa: float, dt: float, heat_capacity: float):
        """Diffuse T (H, W) for one step of dt seconds. Returns (T_new, east_flux, north_flux):
        the edge fluxes in watts are the ones the step applied (east ones evaluated after the
        east-west sweep, north ones after the north-south sweep, as backward Euler does), so
        heat_capacity * A * (T_new - T) / dt == -grid.divergence(east_flux, north_flux) exactly,
        up to rounding."""
        self._prepare(kappa, dt)
        W = self.grid.width

        # east-west sweep (exact solve of the circulant system)
        T1 = np.fft.irfft(np.fft.rfft(T, axis=1) / self._fft_denominator, n=W, axis=1)
        east_neighbour = np.concatenate((T1[:, 1:], T1[:, :1]), axis=1)  # roll_x(T1, -1), faster
        east_flux = heat_capacity * self.g_east * (T1 - east_neighbour)

        # north-south sweep (Thomas algorithm, all columns at once)
        rhs = self.area * T1
        lower, c_prime, denom = self._lower, self._c_prime, self._denom
        d = np.empty_like(rhs)
        d[0] = rhs[0] / denom[0]
        for i in range(1, rhs.shape[0]):
            d[i] = (rhs[i] - lower[i] * d[i - 1]) / denom[i]
        T2 = d  # back substitution in place
        for i in range(rhs.shape[0] - 2, -1, -1):
            T2[i] -= c_prime[i] * T2[i + 1]

        north_flux = self.grid.new_north_flux()
        north_flux[1:-1] = heat_capacity * self.g_north[1:-1] * (T2[:-1] - T2[1:])
        return T2, east_flux, north_flux
