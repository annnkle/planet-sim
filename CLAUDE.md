Biome/climate simulator, NumPy, grid of land/water tiles each with an air column above
I'm deriving the physics yourself — I want scaffolding and tooling, not model advice
Grid: wrap in x via np.roll, zero-flux at the poles via sliced edge arrays sized h+1
Fields as separate whole-grid arrays; static terrain kept separate from mutable state
Edge arrays for east/north only, with a documented sign convention
Output hooks from day one: PNG dump per field, CSV probe rows per tick
