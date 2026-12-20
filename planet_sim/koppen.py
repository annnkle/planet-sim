"""Köppen-Geiger climate classification from 12 monthly means per tile, vectorized over the grid.

Follows Peel, Finlayson & McMahon (2007), the rules behind the widely used Köppen-Geiger maps,
with two choices made for a planet whose seasons may not match Earth's calendar:
  * "summer" is given by the caller: the 6 months when the sun is over the tile's hemisphere
    (Peel's Apr-Sep north of the equator, Oct-Mar south of it, on Earth's calendar). Without
    it, each tile's warmest 6 consecutive months are used -- usually a month later than the
    sun's half-year, because of thermal lag, which can move a tile across the B threshold;
  * the polar group E is tested before the arid group B, so a cold, dry tile is tundra or ice
    cap rather than a cold desert (Peel test B first; very few tiles differ).
As/Aw are not told apart (both Aw). Inputs: T in degrees C, P in mm per month, each (12, H, W).
"""
import numpy as np

# code -> (short description, RGB): the colours of the standard Köppen-Geiger maps.
CLASSES = {
    "Af": ("tropical rainforest", (0, 0, 255)),
    "Am": ("tropical monsoon", (0, 120, 255)),
    "Aw": ("tropical savanna", (70, 170, 250)),
    "BWh": ("hot desert", (255, 0, 0)),
    "BWk": ("cold desert", (255, 150, 150)),
    "BSh": ("hot steppe", (245, 165, 0)),
    "BSk": ("cold steppe", (255, 220, 100)),
    "Csa": ("hot-summer Mediterranean", (255, 255, 0)),
    "Csb": ("warm-summer Mediterranean", (200, 200, 0)),
    "Csc": ("cold-summer Mediterranean", (150, 150, 0)),
    "Cwa": ("humid subtropical, dry winter", (150, 255, 150)),
    "Cwb": ("subtropical highland, dry winter", (100, 200, 100)),
    "Cwc": ("cold subtropical highland", (50, 150, 50)),
    "Cfa": ("humid subtropical", (200, 255, 80)),
    "Cfb": ("temperate oceanic", (100, 255, 80)),
    "Cfc": ("subpolar oceanic", (50, 200, 0)),
    "Dsa": ("hot-summer continental, dry summer", (255, 0, 255)),
    "Dsb": ("warm-summer continental, dry summer", (200, 0, 200)),
    "Dsc": ("subarctic, dry summer", (150, 50, 150)),
    "Dsd": ("extremely cold subarctic, dry summer", (150, 100, 150)),
    "Dwa": ("hot-summer continental, dry winter", (170, 175, 255)),
    "Dwb": ("warm-summer continental, dry winter", (90, 120, 220)),
    "Dwc": ("subarctic, dry winter", (75, 80, 180)),
    "Dwd": ("extremely cold subarctic, dry winter", (50, 0, 135)),
    "Dfa": ("hot-summer continental", (0, 255, 255)),
    "Dfb": ("warm-summer continental", (55, 200, 255)),
    "Dfc": ("subarctic", (0, 125, 125)),
    "Dfd": ("extremely cold subarctic", (0, 70, 95)),
    "ET": ("tundra", (178, 178, 178)),
    "EF": ("ice cap", (102, 102, 102)),
}
CODES = tuple(CLASSES)  # index into this = the class number classify() returns
NO_CLASS = -1  # water (or anything not classified)


def classify(T: np.ndarray, P: np.ndarray, land: np.ndarray, summer: np.ndarray = None) -> np.ndarray:
    """Class index into CODES for every tile, (H, W) int; NO_CLASS where land is False.
    T: monthly mean temperature, deg C, (12, H, W). P: monthly precipitation, mm, (12, H, W).
    summer: optional bool mask, broadcastable to (12, H, W), True for the 6 summer months."""
    T = np.asarray(T, dtype=float)
    P = np.asarray(P, dtype=float)
    MAT = T.mean(axis=0)
    MAP = P.sum(axis=0)
    Thot = T.max(axis=0)
    Tcold = T.min(axis=0)
    Tmon10 = (T > 10.0).sum(axis=0)
    Pdry = P.min(axis=0)

    if summer is None:  # the warmest 6 consecutive months, per tile
        six = np.stack([np.roll(T, -k, axis=0)[:6].sum(axis=0) for k in range(12)])  # (12 starts, H, W)
        start = six.argmax(axis=0)
        month = np.arange(12)[:, None, None]
        summer = ((month - start[None]) % 12) < 6
    summer = np.broadcast_to(summer, T.shape)
    big = 1e30
    Ps = np.where(summer, P, np.nan)
    Pw = np.where(summer, np.nan, P)
    Psdry, Pswet = np.nanmin(Ps, axis=0), np.nanmax(Ps, axis=0)
    Pwdry, Pwwet = np.nanmin(Pw, axis=0), np.nanmax(Pw, axis=0)
    P_summer, P_winter = np.nansum(Ps, axis=0), np.nansum(Pw, axis=0)

    # aridity threshold (mm): depends on when the rain falls
    safe_MAP = np.where(MAP > 0, MAP, big)
    Pth = np.where(P_winter >= 0.7 * safe_MAP, 2.0 * MAT,
                   np.where(P_summer >= 0.7 * safe_MAP, 2.0 * MAT + 28.0, 2.0 * MAT + 14.0))

    code = np.full(T.shape[1:], "", dtype=object)

    # E (polar) first, then B (arid), then A / C / D by temperature
    is_E = Thot < 10.0
    is_B = ~is_E & (MAP < 10.0 * Pth)
    rest = ~is_E & ~is_B
    is_A = rest & (Tcold >= 18.0)
    is_C = rest & ~is_A & (Tcold > 0.0)
    is_D = rest & ~is_A & ~is_C

    code[is_E] = np.where(Thot[is_E] > 0.0, "ET", "EF")

    b2 = np.where(MAP < 5.0 * Pth, "W", "S")
    b3 = np.where(MAT >= 18.0, "h", "k")
    code[is_B] = np.char.add(np.char.add("B", b2[is_B]), b3[is_B])

    a2 = np.where(Pdry >= 60.0, "f", np.where(Pdry >= 100.0 - MAP / 25.0, "m", "w"))
    code[is_A] = np.char.add("A", a2[is_A])

    second = np.where((Psdry < 40.0) & (Psdry < Pwwet / 3.0), "s",
                      np.where(Pwdry < Pswet / 10.0, "w", "f"))
    third = np.where(Thot >= 22.0, "a", np.where(Tmon10 >= 4, "b", "c"))
    third_D = np.where((third == "c") & (Tcold < -38.0), "d", third)
    code[is_C] = np.char.add(np.char.add("C", second[is_C]), third[is_C])
    code[is_D] = np.char.add(np.char.add("D", second[is_D]), third_D[is_D])

    index = {c: i for i, c in enumerate(CODES)}
    out = np.full(T.shape[1:], NO_CLASS, dtype=int)
    for c, i in index.items():
        out[(code == c) & land] = i
    return out


def to_rgb(classes: np.ndarray, water_rgb=(30, 40, 60)) -> np.ndarray:
    """(H, W, 3) uint8 colours for a classify() result; water (NO_CLASS) gets water_rgb."""
    palette = np.array([CLASSES[c][1] for c in CODES] + [water_rgb], dtype=np.uint8)
    return palette[np.where(classes == NO_CLASS, len(CODES), classes)]
