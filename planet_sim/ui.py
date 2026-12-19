import math

import pygame


class Slider:
    """A draggable horizontal slider over [min_val, max_val]. Placeholder UI -- no physics wired in."""

    TRACK_COLOR = (90, 90, 90)
    HANDLE_COLOR = (230, 230, 230)
    HANDLE_RADIUS = 7

    def __init__(self, rect: pygame.Rect, min_val: float, max_val: float, value: float, label: str,
                 log: bool = False, fmt=None):
        self.rect = rect  # the horizontal track
        self.min_val = min_val
        self.max_val = max_val
        self.value = value
        self.label = label
        self.log = log  # track position is linear in log10(value): for quantities spanning decades
        self.fmt = fmt or (lambda v: f"{v:.1f}")  # value -> text shown under the track
        self.dragging = False
        self.visible = True  # when False, ignored by handle_event/draw -- lets a caller show/hide per mode

    def _to_axis(self, v: float) -> float:
        return math.log10(v) if self.log else v

    def _value_from_x(self, x: int) -> float:
        frac = (x - self.rect.left) / self.rect.width
        frac = min(1.0, max(0.0, frac))
        lo, hi = self._to_axis(self.min_val), self._to_axis(self.max_val)
        a = lo + frac * (hi - lo)
        return 10.0**a if self.log else a

    def _handle_x(self) -> int:
        lo, hi = self._to_axis(self.min_val), self._to_axis(self.max_val)
        v = min(max(self.value, self.min_val), self.max_val)
        frac = (self._to_axis(v) - lo) / (hi - lo)
        return int(self.rect.left + frac * self.rect.width)

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Returns True if the value changed this event."""
        if not self.visible:
            return False
        handle_pos = (self._handle_x(), self.rect.centery)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            near_handle = (event.pos[0] - handle_pos[0]) ** 2 + (event.pos[1] - handle_pos[1]) ** 2
            on_track = self.rect.collidepoint(event.pos)
            if near_handle <= (self.HANDLE_RADIUS * 2) ** 2 or on_track:
                self.dragging = True
                self.value = self._value_from_x(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.value = self._value_from_x(event.pos[0])
            return True
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        if not self.visible:
            return
        pygame.draw.line(surface, self.TRACK_COLOR, self.rect.midleft, self.rect.midright, 3)
        pygame.draw.circle(surface, self.HANDLE_COLOR, (self._handle_x(), self.rect.centery), self.HANDLE_RADIUS)

        label_surf = font.render(self.label, True, (255, 255, 255))
        surface.blit(label_surf, (self.rect.left, self.rect.top - 18))

        value_surf = font.render(self.fmt(self.value), True, (255, 255, 255))
        surface.blit(value_surf, (self.rect.left, self.rect.bottom + 4))


class Button:
    """A momentary push button. Clicks are queued and read with take_click(), so a click between
    two frames is never lost and is acted on exactly once."""

    BG_COLOR = (60, 60, 66)
    BORDER_COLOR = (120, 120, 130)
    TEXT_COLOR = (255, 255, 255)

    DISABLED_TEXT_COLOR = (130, 130, 135)

    def __init__(self, rect: pygame.Rect, text: str, label: str = ""):
        self.rect = rect
        self.text = text  # caller may change it, e.g. a Play/Pause toggle
        self.label = label  # optional caption drawn above the button
        self.visible = True  # when False, ignored by handle_event/draw -- lets a caller show/hide per mode
        self.enabled = True  # when False, drawn greyed out and clicks are ignored
        self._clicks = 0

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Returns True if this event clicked the button."""
        if not self.visible or not self.enabled:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self._clicks += 1
            return True
        return False

    def take_click(self) -> bool:
        """True (once per click) if the button was clicked since the last call."""
        if self._clicks:
            self._clicks -= 1
            return True
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        if not self.visible:
            return
        if self.label:
            surface.blit(font.render(self.label, True, self.TEXT_COLOR), (self.rect.left, self.rect.top - 18))
        pygame.draw.rect(surface, self.BG_COLOR, self.rect, border_radius=4)
        pygame.draw.rect(surface, self.BORDER_COLOR, self.rect, width=1, border_radius=4)
        color = self.TEXT_COLOR if self.enabled else self.DISABLED_TEXT_COLOR
        text_surf = font.render(self.text, True, color)
        surface.blit(text_surf, text_surf.get_rect(center=self.rect.center))


class Scrubber:
    """A timeline track over integer positions 0..length-1 (e.g. recorded months). The track spans
    length + pending positions: the recorded part is drawn bright, the pending part (still being
    computed) dim, so the track doubles as a progress bar. Dragging or clicking moves `value`,
    clamped to the recorded part. Year marks every `major` positions when they fit.

    text / right_text are captions the caller sets, drawn above the track's left and right ends."""

    TRACK_COLOR = (70, 70, 76)
    RECORDED_COLOR = (90, 140, 200)
    PENDING_COLOR = (60, 85, 115)
    MARK_COLOR = (150, 150, 160)
    HANDLE_COLOR = (240, 240, 240)
    TEXT_COLOR = (255, 255, 255)
    HANDLE_RADIUS = 7

    def __init__(self, rect: pygame.Rect, major: int = 12):
        self.rect = rect  # the track
        self.major = major
        self.length = 1
        self.pending = 0
        self.value = 0
        self.text = ""
        self.right_text = ""
        self.visible = True
        self.dragging = False

    @property
    def span(self) -> int:
        return max(1, self.length + self.pending)

    def _x(self, i: float) -> int:
        return int(round(self.rect.left + i / max(1, self.span - 1) * self.rect.width))

    def _index_from_x(self, x: int) -> int:
        frac = min(1.0, max(0.0, (x - self.rect.left) / self.rect.width))
        return min(self.length - 1, int(round(frac * (self.span - 1))))

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Returns True if this event moved the value."""
        if not self.visible:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            hit = self.rect.inflate(2 * self.HANDLE_RADIUS, 4 * self.HANDLE_RADIUS)
            if hit.collidepoint(event.pos):
                self.dragging = True
                self.value = self._index_from_x(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.value = self._index_from_x(event.pos[0])
            return True
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        if not self.visible:
            return
        y = self.rect.centery
        pygame.draw.line(surface, self.TRACK_COLOR, self.rect.midleft, self.rect.midright, 4)
        last = self._x(self.length - 1)
        if self.pending:
            pygame.draw.line(surface, self.PENDING_COLOR, (last, y), self.rect.midright, 4)
        pygame.draw.line(surface, self.RECORDED_COLOR, self.rect.midleft, (last, y), 4)
        if self.major and self.rect.width / self.span * self.major >= 6:  # year marks, if not crowded
            for i in range(0, self.span, self.major):
                x = self._x(i)
                pygame.draw.line(surface, self.MARK_COLOR, (x, y + 5), (x, y + 9))
        pygame.draw.circle(surface, self.HANDLE_COLOR, (self._x(self.value), y), self.HANDLE_RADIUS)
        if self.text:
            surface.blit(font.render(self.text, True, self.TEXT_COLOR), (self.rect.left, self.rect.top - 22))
        if self.right_text:
            s = font.render(self.right_text, True, self.TEXT_COLOR)
            surface.blit(s, (self.rect.right - s.get_width(), self.rect.top - 22))


class ButtonGroup:
    """A vertical stack of buttons where exactly one option is active at a time (radio-button style)."""

    BG_COLOR = (60, 60, 66)
    ACTIVE_COLOR = (90, 140, 200)
    BORDER_COLOR = (120, 120, 130)
    TEXT_COLOR = (255, 255, 255)
    BUTTON_H = 26
    GAP = 6

    def __init__(self, rect_top_left: tuple, width: int, label: str, options: list, active: str, horizontal: bool = False):
        self.label = label
        self.options = options
        self.active = active
        self.horizontal = horizontal  # one row of equal-width buttons instead of a vertical stack
        self.visible = True  # when False, ignored by handle_event/draw -- lets a caller show/hide per mode
        self.texts = {}  # option -> display text, for options whose name shouldn't be shown as-is
        x, y = rect_top_left
        self.rects = {}
        n = len(options)
        button_w = (width - (n - 1) * self.GAP) // n
        for i, opt in enumerate(options):
            if horizontal:
                self.rects[opt] = pygame.Rect(x + i * (button_w + self.GAP), y, button_w, self.BUTTON_H)
            else:
                self.rects[opt] = pygame.Rect(x, y + i * (self.BUTTON_H + self.GAP), width, self.BUTTON_H)

    @property
    def height(self) -> int:
        if self.horizontal:
            return self.BUTTON_H
        return len(self.options) * (self.BUTTON_H + self.GAP) - self.GAP

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Returns True if the active option changed this event."""
        if not self.visible:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for opt, rect in self.rects.items():
                if rect.collidepoint(event.pos):
                    changed = opt != self.active
                    self.active = opt
                    return changed
        return False

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        if not self.visible:
            return
        if self.label:
            first_rect = next(iter(self.rects.values()))
            label_surf = font.render(self.label, True, self.TEXT_COLOR)
            surface.blit(label_surf, (first_rect.left, first_rect.top - 18))

        for opt, rect in self.rects.items():
            color = self.ACTIVE_COLOR if opt == self.active else self.BG_COLOR
            pygame.draw.rect(surface, color, rect, border_radius=4)
            pygame.draw.rect(surface, self.BORDER_COLOR, rect, width=1, border_radius=4)
            text_surf = font.render(self.texts.get(opt, opt), True, self.TEXT_COLOR)
            surface.blit(text_surf, text_surf.get_rect(center=rect.center))
