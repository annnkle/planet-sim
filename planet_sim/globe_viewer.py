from typing import Optional

import numpy as np
import pygame
from OpenGL.GL import (
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_LINE_LOOP,
    GL_LINES,
    GL_LINEAR,
    GL_MODELVIEW,
    GL_MODELVIEW_MATRIX,
    GL_NEAREST,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_PROJECTION,
    GL_PROJECTION_MATRIX,
    GL_QUAD_STRIP,
    GL_QUADS,
    GL_REPEAT,
    GL_RGB,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNPACK_ALIGNMENT,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glClear,
    glClearColor,
    glColor3f,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glGetDoublev,
    glLineWidth,
    glLoadIdentity,
    glMatrixMode,
    glPixelStorei,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glTexCoord2f,
    glTexImage2D,
    glTexParameteri,
    glTranslatef,
    glVertex2f,
    glVertex3f,
    glViewport,
)
from OpenGL.GLU import gluOrtho2D, gluPerspective, gluUnProject

from .grid import Grid
from .sphere_mesh import build_sphere_mesh, grid_tex_coords, latlon_to_point, point_to_latlon, ray_sphere_hit
from .ui import Button, ButtonGroup, Slider


def _build_lut(cmap_name: str, n: int = 256) -> np.ndarray:
    import matplotlib.cm as cm

    colors = cm.get_cmap(cmap_name)(np.linspace(0.0, 1.0, n))[:, :3]
    return (colors * 255).astype(np.uint8)


class GlobeViewer:
    """Rotatable/tiltable 3D globe: one field, textured onto a lat/lon sphere. Drag with the left
    mouse button (inside the 3D viewport) to orbit. Mesh resolution is independent of the field's
    array resolution -- the sphere can stay coarse (cheap to draw in immediate-mode GL) while the
    texture stays full-res.

    An optional control panel is drawn to the right of the globe. It's built as a normal 2D pygame
    Surface (reusing Slider, which draws with pygame.draw/font.render) then uploaded as a texture
    and composited over the 3D scene with an orthographic pass -- an OpenGL-flagged display surface
    doesn't support blit()/pygame.draw directly, so 2D UI has to go through a texture like this.
    """

    PANEL_BG_COLOR = (35, 35, 40, 255)
    PANEL_PADDING = 20
    SLIDER_ROW_H = 50
    CLICK_SLOP_PX = 4  # max mouse travel between press and release that still counts as a click
    TEXT_LINE_H = 18
    HOVER_LIGHTEN = 0.5  # fraction of the way to white the tile under the cursor is drawn

    def __init__(
        self,
        grid: Grid,
        window_size=(900, 700),
        cmap: str = "inferno",
        vmin=None,
        vmax=None,
        land_mask: Optional[np.ndarray] = None,
        lat_segments: int = 44,
        lon_segments: int = 88,
        radius: float = 2.0,
        panel_width: int = 0,
    ):
        pygame.init()
        self.viewport_w, self.viewport_h = window_size
        self.panel_width = panel_width
        total_w = self.viewport_w + panel_width
        pygame.display.set_mode((total_w, self.viewport_h), pygame.DOUBLEBUF | pygame.OPENGL)
        pygame.display.set_caption("planet_sim - globe")

        self.grid = grid
        self.lut = _build_lut(cmap)
        self.vmin = vmin
        self.vmax = vmax
        self.land_mask = land_mask
        self.yaw = 0.0
        self.pitch = 20.0
        self.axis_tilt_deg = 0.0  # how far the globe's spin axis leans from vertical (the orbit normal); set by the caller
        self.dragging = False
        self.last_mouse = (0, 0)
        self.press_pos = None  # where the current left-button press started, to tell clicks from drags
        self.selected_cell = None  # (row, col) of the clicked tile, or None
        self.hovered_cell = None  # (row, col) of the tile under the cursor, or None
        self._globe_modelview = None
        self._globe_projection = None
        self.clock = pygame.time.Clock()
        self.radius = radius
        self.font = pygame.font.SysFont(None, 18)
        self.sliders: dict[str, Slider] = {}
        self.button_groups: dict[str, ButtonGroup] = {}
        self.buttons: dict[str, Button] = {}
        self._panel_y = self.PANEL_PADDING  # shared layout cursor, so widgets stack in insertion order
        # Optional bar along the bottom of the 3D viewport (e.g. a timeline). Its widgets use
        # bar-local coordinates: (0, 0) = the bar's top-left, width viewport_w, height BAR_H. While
        # it's shown, the globe is drawn in the area above it.
        self.bar_widgets: dict = {}
        self.bar_visible = False

        glEnable(GL_DEPTH_TEST)
        glEnable(GL_TEXTURE_2D)
        glClearColor(0.05, 0.05, 0.08, 1.0)

        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, self.viewport_w / self.viewport_h, 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)

        self._vertices, mesh_uv = build_sphere_mesh(lat_segments, lon_segments, radius)
        self._tex_coords = grid_tex_coords(mesh_uv, grid.width, grid.height)
        self.texture_id = glGenTextures(1)
        self.panel_texture_id = glGenTextures(1) if panel_width else None
        self.legend_texture_id = glGenTextures(1)
        self._legend_key = None  # what the uploaded legend texture shows, to skip rebuilding it
        self._legend_size = (0, 0)
        self.info_texture_id = glGenTextures(1)
        self._info_key = None
        self._info_size = (0, 0)
        self.bar_texture_id = glGenTextures(1)

    BAR_H = 100
    BAR_BG_COLOR = (30, 30, 35, 255)

    @property
    def bar_height(self) -> int:
        """Height the bottom bar takes from the viewport right now (0 when hidden)."""
        return self.BAR_H if self.bar_visible and self.bar_widgets else 0

    def add_bar_widget(self, name: str, widget):
        """Put a widget (Slider, Button, ButtonGroup, Scrubber -- anything with handle_event(event)
        and draw(surface, font)) in the bottom bar. Its rect must be in bar-local coordinates."""
        self.bar_widgets[name] = widget
        return widget

    def _in_bar(self, pos: tuple) -> bool:
        return pos[0] < self.viewport_w and pos[1] >= self.viewport_h - self.bar_height

    def add_slider(self, name: str, min_val: float, max_val: float, value: float, label: str,
                   log: bool = False, fmt=None) -> Slider:
        """Control panel slider -- read self.sliders[name].value. log=True for a log10 track;
        fmt formats the value shown under it. Rect is in panel-local pixel coordinates (0,0 =
        panel's top-left), not window coordinates."""
        track_w = self.panel_width - 2 * self.PANEL_PADDING
        x = self.PANEL_PADDING
        y = self._panel_y + 24
        slider = Slider(pygame.Rect(x, y, track_w, 4), min_val, max_val, value, label, log=log, fmt=fmt)
        self.sliders[name] = slider
        self._panel_y = y + self.SLIDER_ROW_H - 24
        return slider

    def add_button_group(self, name: str, options: list, active: str, label: str, horizontal: bool = False) -> ButtonGroup:
        """Radio-button-style layer/mode switcher -- reads self.button_groups[name].active.
        Rect is in panel-local pixel coordinates (0,0 = panel's top-left), not window coordinates.
        horizontal=True lays the options out in one row (for short labels like units)."""
        track_w = self.panel_width - 2 * self.PANEL_PADDING
        x = self.PANEL_PADDING
        y = self._panel_y + 24
        group = ButtonGroup((x, y), track_w, label, options, active, horizontal=horizontal)
        self.button_groups[name] = group
        self._panel_y = y + group.height + 20
        return group

    def layout_mark(self) -> int:
        """Current position of the panel's layout cursor (widgets are stacked top-down in the
        order they're added). With layout_reset, lets widget sets that are never shown at the
        same time -- e.g. per-mode or per-tab -- occupy the same space."""
        return self._panel_y

    def layout_reset(self, mark: int) -> None:
        """Move the layout cursor back to a layout_mark(); the next widget is placed there."""
        self._panel_y = mark

    BUTTON_GAP = 6

    def add_button_row(self, label: str, buttons: list) -> list:
        """A row of equal-width push buttons, buttons = [(name, text), ...], with one caption above.
        Read clicks with self.buttons[name].take_click(). Panel-local coordinates, like the sliders."""
        track_w = self.panel_width - 2 * self.PANEL_PADDING
        n = len(buttons)
        w = (track_w - (n - 1) * self.BUTTON_GAP) // n
        y = self._panel_y + 24
        made = []
        for k, (name, text) in enumerate(buttons):
            x = self.PANEL_PADDING + k * (w + self.BUTTON_GAP)
            button = Button(pygame.Rect(x, y, w, ButtonGroup.BUTTON_H), text, label=label if k == 0 else "")
            self.buttons[name] = button
            made.append(button)
        self._panel_y = y + ButtonGroup.BUTTON_H + 20
        return made

    NO_DATA_COLOR = (90, 90, 90)

    def set_cmap(self, cmap: str) -> None:
        """Swap the colormap used to render fields, e.g. when switching to a different data layer."""
        self.lut = _build_lut(cmap)

    def _field_to_rgb(self, field: np.ndarray) -> np.ndarray:
        if field.ndim == 3:  # already colours, (H, W, 3) uint8: drawn as-is, no colormap or land tint
            return self._lighten_hovered(field.astype(np.uint8))  # astype copies
        missing = np.isnan(field)
        vmin = self.vmin if self.vmin is not None else float(np.nanmin(field))
        vmax = self.vmax if self.vmax is not None else float(np.nanmax(field))
        span = vmax - vmin if vmax > vmin else 1.0
        safe_field = np.where(missing, vmin, field)  # placeholder value, overwritten by mask below
        idx = np.clip((safe_field - vmin) / span * (len(self.lut) - 1), 0, len(self.lut) - 1).astype(np.intp)
        rgb = self.lut[idx]  # (H, W, 3)
        rgb = rgb.copy()
        rgb[missing] = self.NO_DATA_COLOR
        if self.land_mask is not None:
            rgb = rgb.copy()
            tint = np.array([0, 40, 0], dtype=np.int16)
            rgb[self.land_mask] = np.clip(rgb[self.land_mask].astype(np.int16) + tint, 0, 255).astype(np.uint8)
        return self._lighten_hovered(rgb)

    def _lighten_hovered(self, rgb: np.ndarray) -> np.ndarray:
        """Modifies rgb in place (pass a copy) and returns it."""
        if self.hovered_cell is not None:
            # light up: blend the hovered texel toward white; with GL_NEAREST that's exactly its tile
            i, j = self.hovered_cell
            px = rgb[i, j].astype(float)
            rgb[i, j] = (px + (255.0 - px) * self.HOVER_LIGHTEN).astype(np.uint8)
        return rgb

    def _update_texture(self, field: np.ndarray) -> None:
        rgb = self._field_to_rgb(field)
        h, w, _ = rgb.shape
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        # REPEAT in u: longitude wraps, and grid_tex_coords pushes the seam just past u=1 onto column 0.
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        # NEAREST: one flat tile per grid cell, no blending between neighbors.
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)  # row width (w*3 bytes) isn't 4-byte aligned; avoid row tearing
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, np.ascontiguousarray(rgb))

    def _globe_viewport(self) -> tuple:
        """(x, y, w, h) in GL window coordinates of the area the globe is drawn in: the viewport
        minus the bottom bar, if shown."""
        bh = self.bar_height
        return (0, bh, self.viewport_w, self.viewport_h - bh)

    def _draw_globe(self) -> None:
        x, y, w, h = self._globe_viewport()
        glViewport(x, y, w, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, w / h, 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, -6.0)
        glRotatef(self.pitch, 1, 0, 0)
        glRotatef(self.yaw, 0, 1, 0)
        # Here "up" is the orbit normal: draw it as a dashed reference, then lean the planet by the
        # axial tilt so its spin axis (model +y) sits axis_tilt_deg away from it. Drag-yaw turns
        # the view about the orbit normal, like walking around a tilted classroom globe.
        self._draw_orbit_normal()
        glRotatef(self.axis_tilt_deg, 0, 0, 1)

        # Kept for picking: exactly the matrices GL drew this frame's globe with (tilt included).
        self._globe_modelview = glGetDoublev(GL_MODELVIEW_MATRIX)
        self._globe_projection = glGetDoublev(GL_PROJECTION_MATRIX)

        glEnable(GL_DEPTH_TEST)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        rows, cols, _ = self._vertices.shape
        for i in range(rows - 1):
            glBegin(GL_QUAD_STRIP)
            for j in range(cols):
                for r in (i, i + 1):
                    glTexCoord2f(*self._tex_coords[r, j])
                    glVertex3f(*self._vertices[r, j])
            glEnd()

        if self.selected_cell is not None:
            self._draw_cell_outline(*self.selected_cell)
        self._draw_spin_axis()

    AXIS_LENGTH = 1.45  # how far the drawn axes reach from the center, in globe radii
    AXIS_NORTH_COLOR = (1.0, 0.35, 0.35)
    AXIS_SOUTH_COLOR = (0.45, 0.6, 1.0)
    ORBIT_NORMAL_COLOR = (0.45, 0.45, 0.5)

    def _draw_spin_axis(self) -> None:
        """The planet's rotation axis through both poles, in model space (+y = north). The part
        inside the globe is hidden by the depth test, leaving a stub out of each pole: red north,
        blue south."""
        r = self.radius * self.AXIS_LENGTH
        glDisable(GL_TEXTURE_2D)
        glLineWidth(3.0)
        glBegin(GL_LINES)
        glColor3f(*self.AXIS_NORTH_COLOR)
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(0.0, r, 0.0)
        glColor3f(*self.AXIS_SOUTH_COLOR)
        glVertex3f(0.0, 0.0, 0.0)
        glVertex3f(0.0, -r, 0.0)
        glEnd()
        glLineWidth(1.0)
        glColor3f(1.0, 1.0, 1.0)  # textures are modulated by the current color; restore white
        glEnable(GL_TEXTURE_2D)

    def _draw_orbit_normal(self, dashes: int = 12) -> None:
        """Dashed vertical reference line (perpendicular to the orbit), same length as the spin axis,
        so the angle between the two shows the axial tilt."""
        r = self.radius * self.AXIS_LENGTH
        ys = np.linspace(-r, r, 2 * dashes + 1)
        glDisable(GL_TEXTURE_2D)
        glColor3f(*self.ORBIT_NORMAL_COLOR)
        glBegin(GL_LINES)
        for k in range(0, len(ys) - 1, 2):
            glVertex3f(0.0, ys[k], 0.0)
            glVertex3f(0.0, ys[k + 1], 0.0)
        glEnd()
        glColor3f(1.0, 1.0, 1.0)
        glEnable(GL_TEXTURE_2D)

    SELECTION_COLOR = (1.0, 1.0, 0.2)
    SELECTION_LIFT = 1.004  # draw the outline just above the surface so it isn't depth-fought

    def _draw_cell_outline(self, row: int, col: int, steps: int = 4) -> None:
        lat_lo, lat_hi, lon_lo, lon_hi = self.grid.cell_bounds(row, col)
        lats = np.linspace(lat_lo, lat_hi, steps + 1)
        lons = np.linspace(lon_lo, lon_hi, steps + 1)
        # walk the cell boundary: south edge east, east edge north, north edge west, west edge south
        path = (
            [(lat_lo, lo) for lo in lons]
            + [(la, lon_hi) for la in lats[1:]]
            + [(lat_hi, lo) for lo in lons[::-1][1:]]
            + [(la, lon_lo) for la in lats[::-1][1:-1]]
        )
        r = self.radius * self.SELECTION_LIFT
        glDisable(GL_TEXTURE_2D)
        glColor3f(*self.SELECTION_COLOR)
        glLineWidth(2.0)
        glBegin(GL_LINE_LOOP)
        for la, lo in path:
            glVertex3f(*latlon_to_point(la, lo, r))
        glEnd()
        glLineWidth(1.0)
        glColor3f(1.0, 1.0, 1.0)  # textures are modulated by the current color; restore white
        glEnable(GL_TEXTURE_2D)

    def pick_cell(self, pos: tuple):
        """(row, col) of the grid cell under window pixel pos, or None if the click misses the globe.
        Unprojects the pixel at the near and far planes with last frame's globe matrices, giving a
        model-space ray, then intersects it with the sphere."""
        if self._globe_modelview is None:
            return None
        win_x = pos[0]
        win_y = self.viewport_h - pos[1]  # pygame y runs down, GL window y runs up
        viewport = self._globe_viewport()
        near = np.array(gluUnProject(win_x, win_y, 0.0, self._globe_modelview, self._globe_projection, viewport))
        far = np.array(gluUnProject(win_x, win_y, 1.0, self._globe_modelview, self._globe_projection, viewport))
        hit = ray_sphere_hit(near, far - near, self.radius)
        if hit is None:
            return None
        return self.grid.cell_at(*point_to_latlon(hit))

    def _draw_info(self, text: str) -> None:
        """Multi-line text box in the 3D viewport's top-left corner (tile info, date). Rebuilt only
        when the text changes."""
        if text != self._info_key:
            lines = [self.font.render(line, True, (255, 255, 255)) for line in text.split("\n")]
            pad = self.LEGEND_PAD
            w = max(s.get_width() for s in lines) + 2 * pad
            h = len(lines) * self.TEXT_LINE_H + 2 * pad - (self.TEXT_LINE_H - lines[0].get_height())
            surf = pygame.Surface((w, h), pygame.SRCALPHA)
            surf.fill(self.LEGEND_BG_COLOR)
            for k, s in enumerate(lines):
                surf.blit(s, (pad, pad + k * self.TEXT_LINE_H))
            self._upload_overlay(self.info_texture_id, surf)
            self._info_size = (w, h)
            self._info_key = text
        w, h = self._info_size
        m = self.LEGEND_MARGIN
        self._draw_overlay(self.info_texture_id, m, self.viewport_h - h - m, w, h)

    def _draw_panel(self) -> None:
        panel_surf = pygame.Surface((self.panel_width, self.viewport_h), pygame.SRCALPHA)
        panel_surf.fill(self.PANEL_BG_COLOR)
        for slider in self.sliders.values():
            slider.draw(panel_surf, self.font)
        for group in self.button_groups.values():
            group.draw(panel_surf, self.font)
        for button in self.buttons.values():
            button.draw(panel_surf, self.font)
        self._upload_overlay(self.panel_texture_id, panel_surf)
        self._draw_overlay(self.panel_texture_id, self.viewport_w, 0, self.panel_width, self.viewport_h)

    def _draw_bar(self) -> None:
        surf = pygame.Surface((self.viewport_w, self.BAR_H), pygame.SRCALPHA)
        surf.fill(self.BAR_BG_COLOR)
        pygame.draw.line(surf, (70, 70, 78), (0, 0), (self.viewport_w, 0))
        for widget in self.bar_widgets.values():
            widget.draw(surf, self.font)
        self._upload_overlay(self.bar_texture_id, surf)
        self._draw_overlay(self.bar_texture_id, 0, 0, self.viewport_w, self.BAR_H)

    def _upload_overlay(self, texture_id, surf: pygame.Surface) -> None:
        """Upload a pygame RGBA surface as a texture, for _draw_overlay."""
        # flipped=True: GL texture row 0 is the bottom texel, pygame surface row 0 is the top pixel
        tex_data = pygame.image.tostring(surf, "RGBA", True)
        glBindTexture(GL_TEXTURE_2D, texture_id)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        w, h = surf.get_size()
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, tex_data)

    def _draw_overlay(self, texture_id, x0: int, y0: int, w: int, h: int) -> None:
        """Composite an uploaded overlay texture over the scene, 1:1 in window pixels. (x0, y0) is
        its bottom-left corner in GL window coordinates (y up from the window's bottom edge)."""
        glBindTexture(GL_TEXTURE_2D, texture_id)
        total_w = self.viewport_w + self.panel_width
        glViewport(0, 0, total_w, self.viewport_h)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        gluOrtho2D(0, total_w, 0, self.viewport_h)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        x1, y1 = x0 + w, y0 + h
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0)
        glVertex2f(x0, y0)
        glTexCoord2f(1, 0)
        glVertex2f(x1, y0)
        glTexCoord2f(1, 1)
        glVertex2f(x1, y1)
        glTexCoord2f(0, 1)
        glVertex2f(x0, y1)
        glEnd()

        glDisable(GL_BLEND)
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()

    LEGEND_BG_COLOR = (20, 20, 25, 200)
    LEGEND_MARGIN = 12  # gap from the viewport's bottom-right corner
    LEGEND_PAD = 10
    LEGEND_BAR_W = 16
    LEGEND_BAR_H = 170

    def _build_legend(self, title: str, ticks: list) -> pygame.Surface:
        """Color bar for the current colormap and vmin..vmax (max at the top), with tick marks at
        each tick's native value and its display label."""
        pad, bar_w, bar_h = self.LEGEND_PAD, self.LEGEND_BAR_W, self.LEGEND_BAR_H
        title_surf = self.font.render(title, True, (255, 255, 255))
        label_surfs = [(native, self.font.render(label, True, (230, 230, 230))) for native, label in ticks]
        label_w = max([s.get_width() for _, s in label_surfs], default=0)
        title_h = title_surf.get_height()
        w = max(pad + bar_w + 8 + label_w + pad, title_surf.get_width() + 2 * pad)
        bar_top = pad + title_h + 8
        h = bar_top + bar_h + pad

        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        surf.fill(self.LEGEND_BG_COLOR)
        surf.blit(title_surf, (pad, pad))
        n = len(self.lut)
        for y in range(bar_h):  # top row = vmax
            color = self.lut[int(round((1.0 - y / (bar_h - 1)) * (n - 1)))]
            pygame.draw.line(surf, tuple(int(c) for c in color), (pad, bar_top + y), (pad + bar_w - 1, bar_top + y))
        pygame.draw.rect(surf, (200, 200, 200), (pad, bar_top, bar_w, bar_h), width=1)

        span = (self.vmax - self.vmin) or 1.0
        for native, label_surf in label_surfs:
            y = bar_top + round((1.0 - (native - self.vmin) / span) * (bar_h - 1))
            pygame.draw.line(surf, (255, 255, 255), (pad + bar_w, y), (pad + bar_w + 4, y))
            surf.blit(label_surf, (pad + bar_w + 8, y - label_surf.get_height() // 2))
        return surf

    SWATCH = 14

    def _build_swatch_legend(self, title: str, swatches: list, columns: int = 1) -> pygame.Surface:
        """One coloured square and label per entry, under a title, filled column by column."""
        pad, sw = self.LEGEND_PAD, self.SWATCH
        title_surf = self.font.render(title, True, (255, 255, 255))
        labels = [self.font.render(label, True, (230, 230, 230)) for _, label in swatches]
        row_h = max(sw, self.TEXT_LINE_H) + 4
        rows = max(1, -(-len(swatches) // columns))
        col_w = max([sw + 8 + s.get_width() for s in labels] + [0]) + 12
        w = max(pad + columns * col_w - 12 + pad, title_surf.get_width() + 2 * pad)
        top = pad + title_surf.get_height() + 8
        h = top + (rows * row_h - 4 if swatches else -8) + pad
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        surf.fill(self.LEGEND_BG_COLOR)
        surf.blit(title_surf, (pad, pad))
        for k, ((color, _), label) in enumerate(zip(swatches, labels)):
            x = pad + (k // rows) * col_w
            y = top + (k % rows) * row_h
            pygame.draw.rect(surf, tuple(int(c) for c in color), (x, y, sw, sw))
            pygame.draw.rect(surf, (200, 200, 200), (x, y, sw, sw), width=1)
            surf.blit(label, (x + sw + 8, y + (sw - label.get_height()) // 2))
        return surf

    def _draw_legend(self, legend: dict) -> None:
        """legend = {"title": str, "ticks": [(native_value, label), ...]} or
        {"title": str, "swatches": [((r, g, b), label), ...]}. Rebuilt only when it or the color
        scale changes; drawn in the 3D viewport's bottom-right corner."""
        if "swatches" in legend:
            key = (legend["title"], tuple((tuple(c), l) for c, l in legend["swatches"]), legend.get("columns", 1))
        else:
            key = (legend["title"], tuple(legend["ticks"]), self.vmin, self.vmax, id(self.lut))
        if key != self._legend_key:
            if "swatches" in legend:
                surf = self._build_swatch_legend(legend["title"], legend["swatches"], legend.get("columns", 1))
            else:
                surf = self._build_legend(legend["title"], legend["ticks"])
            self._upload_overlay(self.legend_texture_id, surf)
            self._legend_size = surf.get_size()
            self._legend_key = key
        w, h = self._legend_size
        x0 = self.viewport_w - w - self.LEGEND_MARGIN
        self._draw_overlay(self.legend_texture_id, x0, self.bar_height + self.LEGEND_MARGIN, w, h)

    def draw(self, field: np.ndarray, hud_text: Optional[str] = None, legend: Optional[dict] = None) -> None:
        """Render one frame. field is either values, (H, W), coloured through the colormap over
        vmin..vmax, or ready-made colours, (H, W, 3) uint8, drawn as they are. hud_text
        (newline-separated) is shown in a box at the viewport's top-left. legend, if given, is
        {"title": str, "ticks": [(native_value, label)]} -- the caller decides units and labels,
        the viewer places ticks on its own vmin..vmax scale -- or, for colours,
        {"title": str, "swatches": [((r, g, b), label)]}."""
        self._update_texture(field)
        total_w = self.viewport_w + self.panel_width
        glViewport(0, 0, total_w, self.viewport_h)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        self._draw_globe()
        if legend is not None and ("swatches" in legend or (self.vmin is not None and self.vmax is not None)):
            self._draw_legend(legend)
        if hud_text:
            self._draw_info(hud_text)
        if self.bar_height:
            self._draw_bar()
        if self.panel_width:
            self._draw_panel()

        pygame.display.flip()

    def poll_events(self) -> dict:
        """Handle this frame's input. Returns {"quit": bool, "keys": [pygame key codes pressed this
        frame]} -- keys other than quit (Esc/q) are left for the caller to interpret."""
        actions = {"quit": False, "keys": []}
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                actions["quit"] = True
                continue
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    actions["quit"] = True
                    continue
                actions["keys"].append(event.key)

            # Slider rects live in panel-local coords (x starts at PANEL_PADDING, e.g. 20), so a
            # translated globe-area click lands at a large negative x and can't collide with one --
            # safe to always forward every mouse event, letting Slider's own dragging flag decide.
            if self.sliders or self.button_groups or self.buttons:
                panel_event = self._translate_to_panel(event)
                for slider in self.sliders.values():
                    slider.handle_event(panel_event)
                for group in self.button_groups.values():
                    group.handle_event(panel_event)
                for button in self.buttons.values():
                    button.handle_event(panel_event)
            # Same idea for the bottom bar: bar-local coords put anything above it at negative y.
            # Every event is forwarded (not just ones inside it) so a drag released elsewhere ends.
            if self.bar_height:
                bar_event = self._translate_to_bar(event)
                for widget in self.bar_widgets.values():
                    widget.handle_event(bar_event)

            # Only start orbiting on a press that lands on the globe's area, not the panel or bar.
            if (event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and event.pos[0] < self.viewport_w
                    and not self._in_bar(event.pos)):
                self.dragging = True
                self.last_mouse = event.pos
                self.press_pos = event.pos
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                # A press+release that barely moved is a click (select a tile), not an orbit drag.
                if self.press_pos is not None:
                    dx = event.pos[0] - self.press_pos[0]
                    dy = event.pos[1] - self.press_pos[1]
                    if dx * dx + dy * dy <= self.CLICK_SLOP_PX**2:
                        self.selected_cell = self.pick_cell(self.press_pos)  # None (deselect) off-globe
                self.dragging = False
                self.press_pos = None
            elif event.type == pygame.MOUSEMOTION and self.dragging:
                dx = event.pos[0] - self.last_mouse[0]
                dy = event.pos[1] - self.last_mouse[1]
                self.yaw += dx * 0.4
                self.pitch = max(-90.0, min(90.0, self.pitch + dy * 0.4))
                self.last_mouse = event.pos

        # Re-picked every frame, not just on motion, so the highlight follows the globe when it
        # rotates under a still cursor. Off while orbiting, so a drag doesn't paint a trail.
        mouse = pygame.mouse.get_pos()
        if self.dragging or not pygame.mouse.get_focused() or mouse[0] >= self.viewport_w or self._in_bar(mouse):
            self.hovered_cell = None
        else:
            self.hovered_cell = self.pick_cell(mouse)
        return actions

    def _translate_to_panel(self, event: pygame.event.Event) -> pygame.event.Event:
        """Slider rects are panel-local; shift window-space mouse events by the panel's x offset."""
        if not hasattr(event, "pos"):
            return event
        x, y = event.pos
        return pygame.event.Event(event.type, {**event.dict, "pos": (x - self.viewport_w, y)})

    def _translate_to_bar(self, event: pygame.event.Event) -> pygame.event.Event:
        """Bar widgets are bar-local; shift window-space mouse events by the bar's y offset."""
        if not hasattr(event, "pos"):
            return event
        x, y = event.pos
        return pygame.event.Event(event.type, {**event.dict, "pos": (x, y - (self.viewport_h - self.BAR_H))})

    def tick(self, fps: int = 30) -> None:
        self.clock.tick(fps)

    def quit(self) -> None:
        pygame.quit()
