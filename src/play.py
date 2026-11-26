"""
Living Canvas: interactive desktop playground for a trained checkpoint.

    python src/play.py --ckpt runs/2026-10-26_v1_long/nca_long.pt
    python src/play.py --ckpt runs/2026-10-26_v1_short/nca.pt --height 900

Drag on the canvas with the left button / finger to erase. On release the selected mode
(Heal or Mutate into an object) is applied to the erased region. Right-drag always heals.

Keys:  H heal · 1..9 mutate into object k · R regrow from seed · Space pause · . single step
       [ ] brush radius · - = speed · F freeze outside the edit · Z show edit zones · Esc quit
"""

import argparse
import math
import os
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # must be set before importing pygame

import numpy as np
import pygame
import torch

from main import apply_edit, brush, compose_target, dilate, load, seed_state, to_rgb

BG = (24, 26, 31)
PANEL_TXT = (220, 222, 228)
DIM_TXT = (140, 144, 155)
BTN = (48, 52, 62)
BTN_ON = (70, 120, 220)
ERASE_RGBA = (40, 110, 255, 120)   # blue: erased interior (as in the mockups)
BAND_RGBA = (255, 150, 40, 120)    # orange: transition band
ID_COLORS = [(90, 175, 255), (235, 75, 65), (120, 180, 70), (240, 185, 40), (175, 95, 225), (60, 205, 195)]
SPEEDS = [1, 2, 4, 8, 16]          # NCA steps per rendered frame


# ---------------------------------------------------------------------------
# Simulation state (no pygame here; a future web front end should mirror this logic)
# ---------------------------------------------------------------------------

class Canvas:
    def __init__(self, model, cfg, lib):
        self.model, self.cfg, self.lib = model, cfg, lib
        self.reset(0)

    def reset(self, obj):
        S = self.cfg.size
        self.x = seed_state(self.cfg)
        self.ids = torch.full((1, S, S), obj, dtype=torch.long)
        self.mask = None                       # None = whole canvas updates
        self.erase = self.update = None        # zones of the last edit, for the overlay
        self.age = 0                           # steps since the last edit / reset

    @torch.no_grad()
    def step(self, n):
        """Run n NCA steps, return the mean time per step in ms."""
        t = time.perf_counter()
        for _ in range(n):
            self.x = self.model(self.x, self.ids, self.mask)
        self.age += n
        return (time.perf_counter() - t) * 1000 / max(n, 1)

    def edit(self, erase, new_id, freeze):
        """Heal (new_id=None) or Mutate with rule B, exactly as in main.demo."""
        x, ids, m = apply_edit(self.x[0], self.ids[0], erase, self.lib, self.cfg.band, new_id)
        self.x, self.ids = x[None], ids[None]
        self.mask = m[None] if freeze else None
        self.erase, self.update = erase, m[0] > 0
        self.age = 0


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def rgb_surface(img):
    """(H,W,3) float [0,1] -> pygame Surface."""
    arr = np.ascontiguousarray((img * 255).astype(np.uint8))
    return pygame.image.frombuffer(arr.tobytes(), (arr.shape[1], arr.shape[0]), "RGB").copy()


def mask_surface(mask, rgba):
    """(H,W) bool -> RGBA Surface with `rgba` where mask is set."""
    m = mask.numpy() if torch.is_tensor(mask) else mask
    arr = np.zeros((*m.shape, 4), np.uint8)
    arr[m] = rgba
    return pygame.image.frombuffer(arr.tobytes(), (m.shape[1], m.shape[0]), "RGBA").copy()


def identity_image(ids, alpha):
    """Identity map c(p) as colours, faded where the target is transparent."""
    cols = np.array(ID_COLORS, np.float32)[ids.numpy() % len(ID_COLORS)] / 255
    a = 0.25 + 0.75 * alpha.numpy()[..., None]
    return 1 - a + a * cols


class Button:
    def __init__(self, rect, label, on_click, is_on=lambda: False, icon=None):
        self.rect, self.label, self.on_click, self.is_on, self.icon = pygame.Rect(rect), label, on_click, is_on, icon

    def draw(self, screen, font):
        pygame.draw.rect(screen, BTN_ON if self.is_on() else BTN, self.rect, border_radius=6)
        if self.icon is not None:
            s = min(self.rect.w, self.rect.h) - 8
            screen.blit(pygame.transform.scale(self.icon, (s, s)), self.icon_pos(s))
        else:
            txt = font.render(self.label() if callable(self.label) else self.label, True, PANEL_TXT)
            screen.blit(txt, txt.get_rect(center=self.rect.center))

    def icon_pos(self, s):
        return self.rect.centerx - s // 2, self.rect.centery - s // 2


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Living Canvas playground",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="path to a checkpoint written by `main.py train`")
    ap.add_argument("--height", type=int, default=720, help="window height in pixels")
    ap.add_argument("--fps", type=int, default=60, help="frame rate limit")
    ap.add_argument("--threads", type=int, default=2, help="torch CPU threads")
    ap.add_argument("--fullscreen", action="store_true", help="fill the whole screen")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model, cfg, lib, names = load(args.ckpt)
    S, n_obj = cfg.size, len(names)
    canvas = Canvas(model, cfg, lib)

    pygame.init()
    pygame.display.set_caption(f"Living Canvas · {args.ckpt}")
    if args.fullscreen:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    else:
        screen = pygame.display.set_mode((args.height + 340, args.height))
    W, H = screen.get_size()
    cell = min(H, W - 340) // S
    view = pygame.Rect(0, (H - cell * S) // 2, cell * S, cell * S)
    font, small, big = pygame.font.SysFont(None, 22), pygame.font.SysFont(None, 18), pygame.font.SysFont(None, 30)
    thumbs = [rgb_surface(to_rgb(o)) for o in lib]

    ui = dict(mode=None, radius=max(2.0, S * 0.12), speed=0, paused=False, freeze=True, zones=False)
    stroke = None        # (H,W) bool erase mask while the finger is down
    stroke_heal = False  # right button: always heal
    last_pt = None
    ms_step = 0.0

    def set_mode(m):
        ui["mode"] = m

    def bump(key, delta, lo, hi):
        ui[key] = min(hi, max(lo, ui[key] + delta))

    # ---- panel layout ----
    px, pw = view.right + 20, W - view.right - 40
    buttons, labels = [], []
    y = view.top + 10
    labels.append((big, "Living Canvas", (px, y))); y += 36
    labels.append((small, "MODE (on release)", (px, y))); y += 20
    buttons.append(Button((px, y, pw, 34), "Heal   [H]", lambda: set_mode(None), lambda: ui["mode"] is None)); y += 42
    labels.append((small, "Mutate into  [1..%d]" % n_obj, (px, y))); y += 20
    bw = min(72, (pw - 8 * (n_obj - 1)) // n_obj)
    for k in range(n_obj):
        buttons.append(Button((px + k * (bw + 8), y, bw, bw), names[k], lambda k=k: set_mode(k),
                              lambda k=k: ui["mode"] == k, icon=thumbs[k]))
    y += bw + 10
    labels.append((small, "Regrow from seed  [R]", (px, y))); y += 20
    for k in range(n_obj):
        buttons.append(Button((px + k * (bw + 8), y, bw, bw), names[k], lambda k=k: canvas.reset(k), icon=thumbs[k]))
    y += bw + 12
    half = (pw - 8) // 2
    buttons.append(Button((px, y, 34, 30), "-", lambda: bump("radius", -0.5, 0.5, S / 2)))
    buttons.append(Button((px + 40, y, pw - 80, 30), lambda: f"brush r = {ui['radius']:.1f} cells", lambda: None))
    buttons.append(Button((px + pw - 34, y, 34, 30), "+", lambda: bump("radius", 0.5, 0.5, S / 2))); y += 38
    buttons.append(Button((px, y, 34, 30), "-", lambda: bump("speed", -1, 0, len(SPEEDS) - 1)))
    buttons.append(Button((px + 40, y, pw - 80, 30), lambda: f"speed: {SPEEDS[ui['speed']]} steps/frame", lambda: None))
    buttons.append(Button((px + pw - 34, y, 34, 30), "+", lambda: bump("speed", 1, 0, len(SPEEDS) - 1))); y += 38
    buttons.append(Button((px, y, half, 30), lambda: "freeze out: " + ("on" if ui["freeze"] else "off"),
                          lambda: ui.update(freeze=not ui["freeze"]), lambda: ui["freeze"]))
    buttons.append(Button((px + half + 8, y, half, 30), "zones [Z]",
                          lambda: ui.update(zones=not ui["zones"]), lambda: ui["zones"])); y += 38
    buttons.append(Button((px, y, pw, 30), lambda: "paused [Space]" if ui["paused"] else "running [Space]",
                          lambda: ui.update(paused=not ui["paused"]), lambda: ui["paused"])); y += 42
    prev = min((pw - 10) // 2, H - y - 60)
    prev_y = y + 18

    def cell_of(pos):
        return (pos[1] - view.top) / cell - 0.5, (pos[0] - view.left) / cell - 0.5

    def paint(pos):
        """Add a brush footprint (interpolated from the last point so fast drags leave no gaps)."""
        nonlocal stroke, last_pt
        cy, cx = cell_of(pos)
        py, px_ = last_pt if last_pt is not None else (cy, cx)
        n = max(1, math.ceil(math.hypot(cy - py, cx - px_) / max(ui["radius"] / 2, 0.5)))
        for i in range(1, n + 1):
            t = i / n
            stroke |= brush(S, py + t * (cy - py), px_ + t * (cx - px_), ui["radius"])
        last_pt = (cy, cx)

    clock = pygame.time.Clock()
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_h:
                    set_mode(None)
                elif pygame.K_1 <= k <= pygame.K_9 and k - pygame.K_1 < n_obj:
                    set_mode(k - pygame.K_1)
                elif k == pygame.K_r:
                    canvas.reset(canvas.ids[0, S // 2, S // 2].item())
                elif k == pygame.K_SPACE:
                    ui["paused"] = not ui["paused"]
                elif k == pygame.K_PERIOD:
                    ms_step = canvas.step(1)
                elif k == pygame.K_LEFTBRACKET:
                    bump("radius", -0.5, 0.5, S / 2)
                elif k == pygame.K_RIGHTBRACKET:
                    bump("radius", 0.5, 0.5, S / 2)
                elif k == pygame.K_MINUS:
                    bump("speed", -1, 0, len(SPEEDS) - 1)
                elif k in (pygame.K_EQUALS, pygame.K_PLUS):
                    bump("speed", 1, 0, len(SPEEDS) - 1)
                elif k == pygame.K_f:
                    ui["freeze"] = not ui["freeze"]
                elif k == pygame.K_z:
                    ui["zones"] = not ui["zones"]
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3):
                if view.collidepoint(ev.pos):
                    stroke, last_pt, stroke_heal = torch.zeros(S, S, dtype=torch.bool), None, ev.button == 3
                    paint(ev.pos)
                elif ev.button == 1:
                    for b in buttons:
                        if b.rect.collidepoint(ev.pos):
                            b.on_click()
            elif ev.type == pygame.MOUSEMOTION and stroke is not None:
                paint(ev.pos)
            elif ev.type == pygame.MOUSEBUTTONUP and stroke is not None:
                if stroke.any():
                    canvas.edit(stroke, None if stroke_heal else ui["mode"], ui["freeze"])
                stroke = None

        # simulation: paused while the finger is down, so the erased cells stay visible
        if stroke is None and not ui["paused"]:
            ms_step = 0.9 * ms_step + 0.1 * canvas.step(SPEEDS[ui["speed"]])

        # ---- draw ----
        screen.fill(BG)
        img = to_rgb(canvas.x[0, :4])
        if stroke is not None:
            img = img.copy()
            img[stroke.numpy()] = 1.0
        screen.blit(pygame.transform.scale(rgb_surface(img), view.size), view)
        if stroke is not None:
            screen.blit(pygame.transform.scale(mask_surface(stroke, ERASE_RGBA), view.size), view)
        elif canvas.erase is not None and (ui["zones"] or canvas.age < 12):
            screen.blit(pygame.transform.scale(mask_surface(canvas.update & ~canvas.erase, BAND_RGBA), view.size), view)
            screen.blit(pygame.transform.scale(mask_surface(canvas.erase, ERASE_RGBA), view.size), view)
        mpos = pygame.mouse.get_pos()
        if view.collidepoint(mpos):
            pygame.draw.circle(screen, (40, 110, 255), mpos, int(ui["radius"] * cell), 2)

        for f, text, pos in labels:
            screen.blit(f.render(text, True, DIM_TXT if f is small else PANEL_TXT), pos)
        for b in buttons:
            b.draw(screen, font)

        target = compose_target(lib, canvas.ids)[0]
        screen.blit(small.render("target T(p)", True, DIM_TXT), (px, prev_y - 16))
        screen.blit(small.render("identity c(p)", True, DIM_TXT), (px + prev + 10, prev_y - 16))
        screen.blit(pygame.transform.scale(rgb_surface(to_rgb(target)), (prev, prev)), (px, prev_y))
        screen.blit(pygame.transform.scale(rgb_surface(identity_image(canvas.ids[0], target[3])), (prev, prev)),
                    (px + prev + 10, prev_y))
        col_w = pw // n_obj
        for k in range(n_obj):
            pygame.draw.rect(screen, ID_COLORS[k % len(ID_COLORS)], (px + k * col_w, prev_y + prev + 8, 10, 10))
            name = names[k]
            while small.size(name)[0] > col_w - 18 and len(name) > 3:
                name = name[:-1]
            screen.blit(small.render(name, True, DIM_TXT), (px + k * col_w + 14, prev_y + prev + 6))
        hud = f"{ms_step:.2f} ms/step   step {canvas.age}   {clock.get_fps():.0f} fps"
        screen.blit(small.render(hud, True, DIM_TXT), (px, H - 24))

        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


if __name__ == "__main__":
    main()
