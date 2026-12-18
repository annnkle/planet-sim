import numpy as np


def build_sphere_mesh(lat_segments: int, lon_segments: int, radius: float = 2.0):
    """Vertices/UVs for a lat/lon sphere, independent of any field's array resolution.

    Row 0 = south pole, matching Grid's convention. Returns:
      vertices: (lat_segments+1, lon_segments+1, 3) float32 -- lon_segments+1 repeats the seam
                column so the texture doesn't tear at the wrap.
      tex_coords: (lat_segments+1, lon_segments+1, 2) float32, u/v in [0, 1].
    Kept free of pygame/OpenGL so the geometry math can be tested without a GL context.
    """
    lat = np.linspace(-np.pi / 2, np.pi / 2, lat_segments + 1)
    lon = np.linspace(-np.pi, np.pi, lon_segments + 1)  # last == first, the seam

    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    x = radius * np.cos(lat_grid) * np.sin(lon_grid)
    y = radius * np.sin(lat_grid)
    z = radius * np.cos(lat_grid) * np.cos(lon_grid)
    vertices = np.stack([x, y, z], axis=-1).astype(np.float32)

    u = np.linspace(0.0, 1.0, lon_segments + 1)
    v = np.linspace(0.0, 1.0, lat_segments + 1)
    u_grid, v_grid = np.meshgrid(u, v)
    tex_coords = np.stack([u_grid, v_grid], axis=-1).astype(np.float32)

    return vertices, tex_coords


def latlon_to_point(lat_deg: float, lon_deg: float, radius: float = 2.0) -> np.ndarray:
    """Model-space point for lat/lon in degrees, same axes as build_sphere_mesh (+y = north pole)."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return radius * np.array([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)])


def point_to_latlon(point) -> tuple:
    """Inverse of latlon_to_point: (lat, lon) in degrees for a model-space point, any radius."""
    x, y, z = point
    r = np.sqrt(x * x + y * y + z * z)
    return float(np.degrees(np.arcsin(np.clip(y / r, -1.0, 1.0)))), float(np.degrees(np.arctan2(x, z)))


def ray_sphere_hit(origin, direction, radius: float = 2.0):
    """Nearest point where the ray origin + t*direction (t >= 0) meets the origin-centered sphere,
    or None if it misses. Used for mouse picking: the ray comes from unprojecting a screen pixel."""
    o = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    b = np.dot(o, d)
    disc = b * b - (np.dot(o, o) - radius * radius)
    if disc < 0.0:
        return None
    t = -b - np.sqrt(disc)  # near intersection; the far one is the back of the globe
    if t < 0.0:
        t = -b + np.sqrt(disc)
        if t < 0.0:
            return None
    return o + t * d


def grid_tex_coords(tex_coords: np.ndarray, width: int, height: int) -> np.ndarray:
    """Remap build_sphere_mesh's plain lat/lon UVs so a (height, width) texture's texel centers
    land on Grid.latlon()'s cell centers, for sharp (GL_NEAREST) per-cell tiles.

    Texel k of n spans [k/n, (k+1)/n], center (k + 0.5) / n. Grid.latlon() puts
      column j at lon -180 + j * 360/W     -> u = lon_frac + 0.5/W   (sample with GL_REPEAT in u,
                                                                      so the seam wraps to column 0)
      row i at lat -90 + i * 180/(H-1)    -> v = (lat_frac * (H-1) + 0.5) / H
    where lon_frac/lat_frac are the input u/v in [0, 1]. Rows 0 and H-1 are centered on the poles,
    so only their equator-side half is on the sphere.
    """
    u = tex_coords[..., 0] + 0.5 / width
    v = (tex_coords[..., 1] * (height - 1) + 0.5) / height
    return np.stack([u, v], axis=-1).astype(np.float32)
