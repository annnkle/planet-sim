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
