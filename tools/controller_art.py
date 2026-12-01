# The signed-distance painter, the stroke labels and the Steam Deck's drawing are ported from Savage Wind Recomp
# runtime/nvn/hw_illust.c @ 8b473e8 (MIT License, Copyright (c) 2026 Revivedx and the Savage Wind Recomp contributors):
# its shapes and the Deck's parts and their places, drawn here in TotK's greys and fitted to TotK's picture. The Xbox
# controller's and the DualSense's outlines are traced from front-on photos of the devices (XBOX_OUTLINE,
# DUALSENSE_OUTLINE), their controls placed where the photos show them.
"""The Controls page's controller picture for the device in use: the Steam Deck, an Xbox controller, a DualSense or a
Steam Controller drawn in the style of TotK's own (Controller_Pro of the Common layout archive: a flat dark body, lighter controls, a
dark outline about 3 texels wide, on a transparent background, 580 x 340), for make_romfs_patches.py --prompts live.

Each drawing is made in Savage Wind's coordinates (its 576 x 288 picture of BOTW's Controls page) and fitted into the
box TotK's Pro Controller fills; draw() returns the RGBA texels and where each control the page's callout lines point
at ended up (BUTTONS), in texels of the picture. Nothing of Nintendo's, Valve's, Microsoft's or Sony's is used: the
shapes are measured off photos of the devices (Savage Wind's measurements for the Steam Deck, our tracing for the Xbox
controller and the DualSense; the photos themselves are not used).
"""
import math

W, H = 580, 340
FIT = (73, 22, 506, 323)   # the box TotK's Pro Controller fills in its picture (x0, y0, x1, y1)
# TotK's greys (measured off Controller_Pro) in the roles Savage Wind's palette has
OUTLINE, BODY, GRIP, BEZEL, SCREEN, DARK, BUTTON, CAP, PAD, MARK = 10, 51, 43, 33, 18, 10, 100, 10, 72, 205
# The controls the callout lines point at (PaSystemController_00.bflyt P_Line<name>_00)
BUTTONS = ('ZL', 'ZR', 'L', 'R', 'Minus', 'Plus', 'LStick', 'RStick', 'CrossKey', 'ABXY')


class Paint:
    """Luminance and alpha planes of the picture; shapes come in Savage Wind's coordinates and are placed by
    (s, ox, oy): x -> ox + x * s."""

    def __init__(self, s=1.0, ox=0.0, oy=0.0, w=W, h=H):
        self.s, self.ox, self.oy, self.w, self.h = s, ox, oy, w, h
        self.lum = [0.0] * (w * h)
        self.alpha = [0.0] * (w * h)

    # shapes, as (kind, params, radius), in texels of the picture
    def circle(self, x, y, r):
        return ('circle', (self.ox + x * self.s, self.oy + y * self.s), r * self.s)

    def box(self, x, y, hw, hh, r):
        return ('box', (self.ox + x * self.s, self.oy + y * self.s, hw * self.s, hh * self.s), r * self.s)

    def seg(self, ax, ay, bx, by, r):
        s = self.s
        return ('seg', (self.ox + ax * s, self.oy + ay * s, self.ox + bx * s, self.oy + by * s), r * s)

    def ellipse(self, x, y, rx, ry):
        return ('ellipse', (self.ox + x * self.s, self.oy + y * self.s, rx * self.s, ry * self.s), 0.0)

    def at(self, x, y):
        """A point in Savage Wind's coordinates, in the picture's texels."""
        return (self.ox + x * self.s, self.oy + y * self.s)

    @staticmethod
    def sd(shape, x, y):
        kind, p, r = shape
        if kind == 'circle':
            return math.hypot(x - p[0], y - p[1]) - r
        if kind == 'ellipse':
            return (math.hypot((x - p[0]) / p[2], (y - p[1]) / p[3]) - 1) * min(p[2], p[3])
        if kind == 'box':
            qx, qy = abs(x - p[0]) - p[2] + r, abs(y - p[1]) - p[3] + r
            return math.hypot(max(qx, 0), max(qy, 0)) + min(max(qx, qy), 0) - r
        dx, dy = p[2] - p[0], p[3] - p[1]
        h = min(max(((x - p[0]) * dx + (y - p[1]) * dy) / max(dx * dx + dy * dy, 1e-6), 0), 1)
        return math.hypot(x - p[0] - dx * h, y - p[1] - dy * h) - r

    def _over(self, i, c, lum):
        a0 = self.alpha[i]
        a = c + a0 * (1 - c)
        self.lum[i] = (lum * c + self.lum[i] * a0 * (1 - c)) / max(a, 1e-6)
        self.alpha[i] = a

    def _bounds(self, shape, pad):
        kind, p, r = shape
        if kind == 'box':
            x0, x1, y0, y1 = p[0] - p[2], p[0] + p[2], p[1] - p[3], p[1] + p[3]
        elif kind == 'circle':
            x0, x1, y0, y1 = p[0] - r, p[0] + r, p[1] - r, p[1] + r
        elif kind == 'ellipse':
            x0, x1, y0, y1 = p[0] - p[2], p[0] + p[2], p[1] - p[3], p[1] + p[3]
        else:
            x0, x1, y0, y1 = min(p[0], p[2]) - r, max(p[0], p[2]) + r, min(p[1], p[3]) - r, max(p[1], p[3]) + r
        return (max(int(math.floor(x0 - pad)), 0), min(int(math.ceil(x1 + pad)), self.w),
                max(int(math.floor(y0 - pad)), 0), min(int(math.ceil(y1 + pad)), self.h))

    def paint(self, shape, lum, ring=0.0):
        """shape in grey lum over what is there; ring > 0 (Savage Wind's units): only a band that thick on its edge."""
        ring *= self.s
        X0, X1, Y0, Y1 = self._bounds(shape, ring + 2)
        for y in range(Y0, Y1):
            for x in range(X0, X1):
                d = self.sd(shape, x + 0.5, y + 0.5)
                if ring > 0:
                    d = abs(d + ring / 2) - ring / 2
                c = min(max(0.5 - d, 0), 1)
                if c > 0:
                    self._over(y * self.w + x, c, lum)

    def body(self, parts, k=0.0, cut=None, tone=()):
        """The body: parts as one shape, their joins rounded k (Savage Wind's units), less cut (the arch between a
        controller's grips); the outline grey 3 texels in, the body inside, GRIP inside the shapes of tone."""
        k *= self.s
        for y in range(self.h):
            py = y + 0.5
            for x in range(self.w):
                px, d = x + 0.5, 1e9
                for part in parts:
                    e = self.sd(part, px, py)
                    if k > 0:   # polynomial smooth minimum
                        hh = min(max(0.5 + 0.5 * (e - d) / k, 0), 1)
                        d = e * (1 - hh) + d * hh - k * hh * (1 - hh)
                    else:
                        d = min(d, e)
                if cut:        # smooth maximum with the cut's outside
                    e, kc = -self.sd(cut, px, py), 10 * self.s
                    hh = min(max(0.5 - 0.5 * (e - d) / kc, 0), 1)
                    d = e * (1 - hh) + d * hh + kc * hh * (1 - hh)
                c = min(max(0.5 - d, 0), 1)
                if c <= 0:
                    continue
                inner, fill = min(max(0.5 - (d + 3), 0), 1), BODY
                for t in tone:
                    g = min(max(0.5 - self.sd(t, px, py), 0), 1)
                    fill = fill * (1 - g) + GRIP * g
                self._over(y * self.w + x, c, OUTLINE * (1 - inner) + fill * inner)

    def label(self, text, cx, cy, h, lum):
        """Capitals and digits drawn as strokes, h tall, centred on (cx, cy) (Savage Wind's units)."""
        w, gap, t = h * 0.62, h * 0.28, max(h * 0.09, 0.8 / self.s)
        x = cx - (len(text) * w + (len(text) - 1) * gap) / 2
        top, bot, mid = cy - h / 2, cy + h / 2, cy
        s = lambda ax, ay, bx, by: self.paint(self.seg(ax, ay, bx, by, t), lum)
        for ch in text:
            r, c = x + w, x + w / 2
            if ch == 'A':
                s(x, bot, c, top), s(c, top, r, bot), s(x + w * 0.22, mid + h * 0.12, r - w * 0.22, mid + h * 0.12)
            elif ch == 'B':
                s(x, top, x, bot), s(x, top, r - w * 0.3, top), s(x, mid, r - w * 0.25, mid), s(x, bot, r - w * 0.25, bot)
                s(r - w * 0.3, top, r - w * 0.05, top + h * 0.12), s(r - w * 0.05, top + h * 0.12, r - w * 0.05, mid - h * 0.12)
                s(r - w * 0.05, mid - h * 0.12, r - w * 0.3, mid), s(r - w * 0.25, mid, r, mid + h * 0.13)
                s(r, mid + h * 0.13, r, bot - h * 0.13), s(r, bot - h * 0.13, r - w * 0.25, bot)
            elif ch == 'X':
                s(x, top, r, bot), s(r, top, x, bot)
            elif ch == 'Y':
                s(x, top, c, mid), s(r, top, c, mid), s(c, mid, c, bot)
            x += w + gap

    def rgba(self):
        out = bytearray(self.w * self.h * 4)
        for i, (l, a) in enumerate(zip(self.lum, self.alpha)):
            g, al = max(0, min(255, round(l))), max(0, min(255, round(a * 255)))
            out[4 * i:4 * i + 4] = bytes((g, g, g, al))
        return bytes(out)


# ---- the parts, as Savage Wind draws them (its stick, face button, d-pad and trackpad)
def stick(p, x, y):
    p.paint(p.circle(x, y, 17), DARK), p.paint(p.circle(x, y, 14), BUTTON), p.paint(p.circle(x, y, 10), CAP, ring=1.4)


def pad_stick(p, x, y, r):
    p.paint(p.circle(x, y, r), DARK), p.paint(p.circle(x, y, r * 0.8), BUTTON)
    p.paint(p.circle(x, y, r * 0.55), CAP, ring=1.4)


def face_button(p, x, y, text, r=7.5):
    p.paint(p.circle(x, y, r), CAP), p.paint(p.circle(x, y, r * 0.8), BUTTON)
    p.label(text, x, y, r * 0.8, MARK)


def dpad(p, x, y):
    p.paint(p.box(x, y, 17, 6.5, 2.5), DARK), p.paint(p.box(x, y, 6.5, 17, 2.5), DARK)
    p.paint(p.box(x, y, 15.5, 5, 2), BUTTON), p.paint(p.box(x, y, 5, 15.5, 2), BUTTON)
    for dx, dy in ((0, -10.5), (0, 10.5), (-10.5, 0), (10.5, 0)):   # the arrows' notches
        p.paint(p.circle(x + dx, y + dy, 1.8), CAP)


def trackpad(p, x, y):
    p.paint(p.box(x, y, 26, 28, 7), OUTLINE), p.paint(p.box(x, y, 24, 26, 6), PAD)


def pill(p, x, y, hw, hh, lum=BUTTON):
    p.paint(p.box(x, y, hw, hh, hh), lum)


def grille(p, x, y):   # a speaker's holes
    for r in range(3):
        for c in range(6 - (r & 1)):
            p.paint(p.circle(x - 10 + c * 4 + (r & 1) * 2, y - 4 + r * 4, 1.1), BEZEL)


def ps_symbol(p, x, y, which, lum):
    r, t = 5.2, 0.9
    if which == 0:   # triangle
        for a, b in (((x, y - r), (x - r * 0.9, y + r * 0.6)), ((x - r * 0.9, y + r * 0.6), (x + r * 0.9, y + r * 0.6)),
                     ((x + r * 0.9, y + r * 0.6), (x, y - r))):
            p.paint(p.seg(*a, *b, t), lum)
    elif which == 1:   # square
        p.paint(p.box(x, y, r * 0.75, r * 0.75, 0.5), lum, ring=t * 2)
    elif which == 2:   # circle
        p.paint(p.circle(x, y, r * 0.85), lum, ring=t * 2)
    else:   # cross
        p.paint(p.seg(x - r * 0.75, y - r * 0.75, x + r * 0.75, y + r * 0.75, t), lum)
        p.paint(p.seg(x + r * 0.75, y - r * 0.75, x - r * 0.75, y + r * 0.75, t), lum)


# ---- the devices, each: (draw(p), bounds in Savage Wind's coordinates, the controls' places in them, the d-pad's and
# the face buttons' extents across, for the page's diamonds around them)
def deck(p):
    """The Steam Deck from the front: each side the d-pad / face buttons outside at the top, the stick inside, the
    trackpad under it, View / Menu above the stick; the screen between."""
    p.paint(p.box(80, 40, 44, 10, 8), DARK), p.paint(p.box(496, 40, 44, 10, 8), DARK)   # the shoulders, behind the top
    p.body([p.box(288, 144, 270, 108, 46)])
    p.paint(p.box(288, 144, 160, 101, 10), BEZEL)
    p.paint(p.box(288, 144, 145, 90, 3), SCREEN)
    dpad(p, 47, 73), stick(p, 106, 84), trackpad(p, 86, 146), pill(p, 80, 50, 6, 4)
    p.paint(p.box(86, 190, 13, 5.5, 2.5), BUTTON)   # STEAM
    grille(p, 86, 212)
    for x, y, t in ((529, 60, 'Y'), (516, 73, 'X'), (542, 73, 'B'), (529, 86, 'A')):
        face_button(p, x, y, t)
    stick(p, 470, 84), trackpad(p, 490, 146), pill(p, 496, 50, 6, 4)
    p.paint(p.box(490, 190, 13, 5.5, 2.5), BUTTON)   # ...
    for i in (-1, 0, 1):
        p.paint(p.circle(490 + i * 4.5, 190, 1.2), MARK)
    grille(p, 490, 212)


DECK = (deck, (18, 30, 558, 252), {
    'ZL': (64, 32), 'ZR': (512, 32), 'L': (96, 36), 'R': (480, 36), 'Minus': (80, 50), 'Plus': (496, 50),
    'LStick': (106, 84), 'RStick': (470, 84), 'CrossKey': (47, 73), 'ABXY': (529, 73)},
    {'CrossKey': 34, 'ABXY': 41})


# ---- the Xbox controller and the DualSense, drawn in the picture's own texels in the style of TotK's Pro Controller
# (its sticks, round face buttons with their letters, grey d-pad and shoulders showing over the top edge), on a body of
# its proportions shaped as the device's
def pro_stick(p, x, y, r=31.0):
    p.paint(p.circle(x, y, r), OUTLINE), p.paint(p.circle(x, y, r - 3), 33)
    p.paint(p.circle(x, y, r * 0.71), BUTTON), p.paint(p.circle(x, y, r * 0.52), 72, ring=2)


def pro_face(p, x, y, text=None, symbol=None, r=15.0):
    p.paint(p.circle(x, y, r + 2), OUTLINE), p.paint(p.circle(x, y, r), BUTTON)
    if text:
        p.label(text, x, y, 11, MARK)
    if symbol is not None:
        _symbol(p, x, y, symbol)


def _symbol(p, x, y, which):   # the PlayStation shapes, white, about a letter's size
    r, t = 7.0, 1.1
    if which == 0:
        for a, b in (((x, y - r), (x - r, y + r * 0.7)), ((x - r, y + r * 0.7), (x + r, y + r * 0.7)),
                     ((x + r, y + r * 0.7), (x, y - r))):
            p.paint(p.seg(*a, *b, t), MARK)
    elif which == 1:
        p.paint(p.box(x, y, r * 0.8, r * 0.8, 0.5), MARK, ring=t * 2)
    elif which == 2:
        p.paint(p.circle(x, y, r * 0.85), MARK, ring=t * 2)
    else:
        p.paint(p.seg(x - r * 0.75, y - r * 0.75, x + r * 0.75, y + r * 0.75, t), MARK)
        p.paint(p.seg(x + r * 0.75, y - r * 0.75, x - r * 0.75, y + r * 0.75, t), MARK)


def pro_dpad(p, x, y):
    p.paint(p.box(x, y, 34, 13, 4), OUTLINE), p.paint(p.box(x, y, 13, 34, 4), OUTLINE)
    p.paint(p.box(x, y, 32, 11, 3), BUTTON), p.paint(p.box(x, y, 11, 32, 3), BUTTON)
    for dx, dy in ((0, -22), (0, 22), (-22, 0), (22, 0)):
        p.paint(p.circle(x + dx, y + dy, 2.5), 72)


def small_button(p, x, y, r=9):
    p.paint(p.circle(x, y, r + 2), OUTLINE), p.paint(p.circle(x, y, r), BUTTON)


def shoulders(p, lx, rx, y, hw, hh):   # the shoulder buttons over the top edge, behind the body
    for x in (lx, rx):
        p.paint(p.box(x, y, hw + 2.5, hh + 2.5, hh), OUTLINE), p.paint(p.box(x, y, hw, hh, hh - 2), 72)


def pill_button(p, x, y, hw, hh):
    p.paint(p.box(x, y, hw + 2, hh + 2, hh + 1.5), OUTLINE), p.paint(p.box(x, y, hw, hh, hh), BUTTON)


def _inset(poly, d):
    """poly moved d texels inward along each vertex's normal (the outlines are smooth: no sharp corners)."""
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))
    sign = 1 if area > 0 else -1
    out, n = [], len(poly)
    for i in range(n):
        (ax, ay), (bx, by) = poly[i - 1], poly[(i + 1) % n]
        tx, ty = bx - ax, by - ay
        l = math.hypot(tx, ty) or 1
        out.append((poly[i][0] - sign * ty / l * d, poly[i][1] + sign * tx / l * d))
    return out


def traced_body(p, poly):
    """A body outlined as TotK's: the outline grey, the body 3 texels in."""
    fill_polys(p, [poly], OUTLINE)
    fill_polys(p, [_inset(poly, 3.0)], BODY)


def stroke(p, poly, r=0.9, closed=True):
    pts = poly + poly[:1] if closed else poly
    for a, b in zip(pts, pts[1:]):
        p.paint(p.seg(*a, *b, r), OUTLINE)


# The outlines, traced off front-on photos of the devices (made symmetric, smoothed, and scaled into the box TotK's
# Pro Controller fills, the shoulder buttons left out), in texels of the picture; the controls' places are measured
# off the same photos.
XBOX_OUTLINE = [
    (468.3, 321.4), (463.5, 321.6), (458.0, 319.7), (455.1, 317.9), (444.9, 309.5), (432.3, 296.7), (401.9, 258.2),
    (390.9, 247.9), (383.2, 243.2), (375.6, 240.4), (369.5, 238.8), (356.8, 237.5), (223.2, 237.5), (213.2, 238.4),
    (206.4, 239.8), (200.8, 241.5), (195.4, 243.9), (191.2, 246.4), (185.1, 251.2), (178.1, 258.2), (172.9, 264.4),
    (161.6, 279.5), (147.0, 297.5), (135.1, 309.5), (124.9, 317.9), (118.8, 321.1), (113.7, 321.7), (106.6, 319.9),
    (97.3, 314.7), (90.9, 309.7), (85.5, 303.2), (80.3, 294.4), (77.7, 288.2), (74.8, 276.1), (73.5, 265.4),
    (73.4, 256.6), (74.6, 244.9), (76.9, 229.0), (81.1, 209.3), (86.8, 187.1), (94.9, 160.0), (108.9, 120.1),
    (124.5, 81.3), (130.9, 67.0), (145.0, 45.4), (150.2, 40.2), (159.5, 34.0), (164.3, 32.0), (169.8, 30.8),
    (175.6, 30.3), (208.3, 30.5), (211.0, 31.1), (211.8, 31.8), (201.6, 34.0), (201.3, 34.8), (201.7, 35.2),
    (203.5, 35.7), (218.9, 34.4), (361.1, 34.4), (376.5, 35.7), (378.3, 35.2), (378.7, 34.8), (378.4, 34.0),
    (368.4, 31.9), (368.5, 31.3), (370.6, 30.7), (374.4, 30.3), (404.4, 30.3), (411.5, 31.0), (416.9, 32.4),
    (420.5, 34.0), (427.4, 38.4), (431.7, 41.9), (436.6, 47.4), (449.1, 67.0), (458.7, 88.5), (468.4, 113.0),
    (480.9, 147.1), (493.2, 187.1), (501.2, 219.5), (504.8, 240.3), (506.5, 255.1), (506.5, 265.4), (504.6, 279.1),
    (502.8, 286.6), (500.2, 293.3), (494.5, 303.2), (488.0, 310.7), (482.7, 314.7), (475.5, 318.9),
]

DUALSENSE_OUTLINE = [
    (460.7, 322.4), (454.0, 322.8), (446.5, 321.5), (441.9, 319.3), (437.2, 315.4), (435.5, 311.4), (436.2, 301.4),
    (435.2, 296.7), (415.1, 247.3), (408.2, 232.7), (401.8, 224.8), (394.4, 219.6), (387.2, 216.4), (382.0, 215.3),
    (375.7, 215.4), (358.5, 217.7), (337.3, 216.8), (242.7, 216.8), (221.5, 217.7), (203.1, 215.3), (196.2, 215.5),
    (191.2, 217.0), (185.6, 219.6), (178.2, 224.8), (174.0, 229.5), (170.2, 235.8), (157.1, 265.9), (144.8, 296.7),
    (143.8, 301.4), (144.5, 311.4), (142.8, 315.4), (141.0, 317.3), (136.2, 320.4), (131.7, 322.0), (127.2, 322.7),
    (115.8, 322.1), (110.3, 320.8), (106.6, 319.3), (102.0, 316.0), (95.0, 307.7), (88.8, 301.6), (84.5, 295.8),
    (82.5, 292.1), (80.2, 286.5), (77.8, 278.3), (74.4, 260.9), (73.1, 251.4), (72.4, 236.6), (72.5, 220.2),
    (74.1, 199.2), (75.8, 186.1), (77.7, 173.4), (82.4, 150.0), (87.9, 127.6), (91.5, 116.1), (94.8, 105.4),
    (103.3, 83.1), (115.8, 55.9), (122.6, 48.2), (128.5, 38.7), (131.3, 36.6), (136.0, 34.9), (140.1, 34.3),
    (176.8, 34.3), (191.8, 38.8), (198.3, 38.3), (216.1, 35.3), (232.9, 34.3), (350.7, 34.4), (365.7, 35.5),
    (386.1, 38.8), (390.7, 38.4), (399.7, 35.0), (403.2, 34.3), (439.9, 34.3), (444.8, 35.1), (449.8, 37.2),
    (452.8, 40.5), (457.7, 48.6), (462.5, 53.6), (464.8, 57.0), (476.2, 81.9), (486.1, 108.0), (492.1, 127.6),
    (496.1, 143.4), (501.9, 171.3), (505.6, 196.5), (507.5, 220.2), (507.6, 236.6), (506.6, 254.5), (502.2, 278.3),
    (499.8, 286.5), (497.5, 292.1), (491.9, 300.8), (476.3, 317.5), (469.7, 320.8),
]

# the DualSense's black middle: below the touchpad, round the sticks and down the grips' insides
DUALSENSE_PANEL = [
    (451.9, 315.0), (449.8, 315.0), (447.8, 314.2), (445.9, 311.9), (436.4, 286.9), (424.0, 257.6), (415.2, 240.0),
    (408.7, 229.7), (402.6, 222.8), (396.1, 217.9), (388.7, 214.9), (381.4, 213.8), (373.5, 214.2), (363.5, 215.8),
    (216.5, 215.8), (206.5, 214.2), (198.6, 213.8), (192.9, 214.5), (187.9, 216.0), (180.2, 220.4), (174.6, 225.6),
    (171.3, 229.7), (164.8, 240.0), (152.6, 265.3), (143.4, 287.4), (134.9, 310.2), (133.1, 313.4), (130.6, 314.9),
    (127.4, 315.0), (113.3, 312.6), (111.5, 311.6), (111.2, 310.4), (114.9, 305.0), (118.1, 297.6), (129.7, 262.6),
    (140.6, 234.6), (152.7, 207.2), (161.2, 190.3), (172.2, 171.0), (183.6, 154.0), (200.3, 134.2), (207.2, 124.3),
    (209.0, 122.9), (212.1, 122.1), (222.3, 122.2), (225.4, 122.8), (231.3, 125.1), (237.1, 126.0), (342.9, 126.0),
    (348.7, 125.1), (354.6, 122.8), (357.7, 122.2), (369.6, 122.4), (372.8, 124.3), (379.7, 134.2), (398.0, 156.1),
    (405.9, 167.9), (419.9, 192.4), (427.3, 207.2), (438.0, 231.1), (450.3, 262.6), (461.9, 297.6), (465.1, 305.0),
    (468.8, 310.4), (468.5, 311.6), (466.7, 312.6),
]


def xbox(p):
    """An Xbox Series controller: the left stick above the d-pad on the left, the face buttons above the right stick;
    the Xbox button at the top centre, View and Menu below it, Share between them."""
    shoulders(p, 187, 393, 33, 44, 9)
    traced_body(p, XBOX_OUTLINE)
    pro_stick(p, 179, 103, 29)
    p.paint(p.circle(233, 176, 35), OUTLINE), p.paint(p.circle(233, 176, 32.5), 33)   # the d-pad's dish
    pro_dpad(p, 233, 176)
    pro_stick(p, 347, 172, 29)
    for x, y, t in ((403, 74, 'Y'), (374, 103, 'X'), (432, 103, 'B'), (403, 134, 'A')):
        pro_face(p, x, y, t, r=13.5)
    small_button(p, 290, 60, 15)                                   # the Xbox button
    small_button(p, 258, 103, 9), small_button(p, 322, 103, 9)     # View, Menu
    pill_button(p, 290, 128, 8, 4)                                 # Share


XBOX = (xbox, FIT, {
    'ZL': (160, 28), 'ZR': (420, 28), 'L': (187, 33), 'R': (393, 33), 'Minus': (258, 103), 'Plus': (322, 103),
    'LStick': (179, 103), 'RStick': (347, 172), 'CrossKey': (233, 176), 'ABXY': (403, 104)},
    {'CrossKey': 72, 'ABXY': 87})


def ps5(p):
    """A DualSense: the d-pad's four buttons and the face buttons high on the outside, the sticks low and inboard; the
    touchpad across the top between Create and Options, the PS button between the sticks, the mute button under it;
    the middle in a darker grey, as the device's is black."""
    shoulders(p, 154, 426, 37, 28, 9)
    traced_body(p, DUALSENSE_OUTLINE)
    fill_polys(p, [DUALSENSE_PANEL], 33)
    stroke(p, DUALSENSE_PANEL)
    stroke(p, _inset(DUALSENSE_OUTLINE, 1.5), 1.5)                  # the outline again over the panel's edge
    p.paint(p.box(290, 78, 90, 45, 14), OUTLINE), p.paint(p.box(290, 78, 87, 42, 12), 62)   # the touchpad
    for dx, dy, across in ((0, -21, 0), (0, 21, 0), (-21, 0, 1), (21, 0, 1)):   # the d-pad's four buttons
        w2, h2 = (14, 10) if across else (10, 14)
        p.paint(p.box(154 + dx, 111 + dy, w2 + 2, h2 + 2, 3.5), OUTLINE)
        p.paint(p.box(154 + dx, 111 + dy, w2, h2, 2.5), BUTTON)
    pro_stick(p, 222, 171, 26), pro_stick(p, 358, 171, 26)
    for i, (x, y) in enumerate(((425, 80), (393, 111), (457, 111), (425, 143))):   # triangle, square, circle, cross
        pro_face(p, x, y, symbol=i, r=13)
    pill_button(p, 189, 63, 3.5, 9), pill_button(p, 391, 63, 3.5, 9)   # Create, Options
    small_button(p, 290, 171, 9)                                         # PS
    pill_button(p, 290, 193, 9, 2.5)                                     # mute
    for dx in (-12, -4, 4, 12):                                          # the speaker
        for dy in (-3, 3):
            p.paint(p.circle(290 + dx + (dy > 0) * 0, 139 + dy, 1.4), 72)


PS5 = (ps5, FIT, {
    'ZL': (140, 30), 'ZR': (440, 30), 'L': (154, 37), 'R': (426, 37), 'Minus': (189, 63), 'Plus': (391, 63),
    'LStick': (222, 171), 'RStick': (358, 171), 'CrossKey': (154, 111), 'ABXY': (425, 111)},
    {'CrossKey': 70, 'ABXY': 90})


def steam(p):
    """The Steam Controller (2026): the Steam Deck's controls without its screen, in a controller's body: the d-pad and
    the face buttons high on the outside, the sticks inboard of them, a square trackpad under each stick; View and Menu
    at the top centre, the Steam button and the ... button between the trackpads; the bumpers over the top edge."""
    p.paint(p.box(176, 34, 40, 10, 9), DARK), p.paint(p.box(400, 34, 40, 10, 9), DARK)   # the bumpers, behind the top
    p.body([p.box(288, 116, 192, 88, 58), p.seg(140, 150, 160, 236, 40), p.seg(436, 150, 416, 236, 40)], 30,
           p.ellipse(288, 268, 92, 74))
    dpad(p, 146, 82), stick(p, 214, 88), trackpad(p, 204, 156)
    for x, y, t in ((430, 69, 'Y'), (417, 82, 'X'), (443, 82, 'B'), (430, 95, 'A')):
        face_button(p, x, y, t)
    stick(p, 362, 88), trackpad(p, 372, 156)
    pill(p, 258, 58, 6, 4), pill(p, 318, 58, 6, 4)   # View, Menu
    p.paint(p.box(288, 118, 13, 5.5, 2.5), BUTTON)   # Steam
    p.paint(p.box(288, 138, 9, 4, 2), BUTTON)   # ...
    for i in (-1, 0, 1):
        p.paint(p.circle(288 + i * 3.5, 138, 1), MARK)


STEAM = (steam, (100, 24, 476, 276), {
    'ZL': (160, 30), 'ZR': (416, 30), 'L': (190, 36), 'R': (386, 36), 'Minus': (258, 58), 'Plus': (318, 58),
    'LStick': (214, 88), 'RStick': (362, 88), 'CrossKey': (146, 82), 'ABXY': (430, 82)},
    {'CrossKey': 34, 'ABXY': 41})

DEVICES = {'deck': DECK, 'xbox': XBOX, 'ps5': PS5, 'steam': STEAM}

# Each control on its own, in the drawing's coordinates (as the places above), for the Special Controls tips' circles
# (tools/action_guide.py): North / West / East / South are the face buttons by place, Home and Capture the device's
# buttons in their places (the Steam / Xbox / PS button; the ... / Share / touchpad).
def _dpad_arms(x, y, d):
    return {'DUp': (x, y - d), 'DDown': (x, y + d), 'DLeft': (x - d, y), 'DRight': (x + d, y)}


DETAIL = {
    'deck': {**_dpad_arms(47, 73, 10.5), 'North': (529, 60), 'West': (516, 73), 'East': (542, 73), 'South': (529, 86),
             'Home': (86, 190), 'Capture': (490, 190)},
    'xbox': {**_dpad_arms(233, 176, 22), 'North': (403, 74), 'West': (374, 103), 'East': (432, 103),
             'South': (403, 134), 'Home': (290, 60), 'Capture': (290, 128)},
    'ps5': {**_dpad_arms(154, 111, 21), 'North': (425, 80), 'West': (393, 111), 'East': (457, 111),
            'South': (425, 143), 'Home': (290, 171), 'Capture': (290, 78)},
    'steam': {**_dpad_arms(146, 82, 10.5), 'North': (430, 69), 'West': (417, 82), 'East': (443, 82),
              'South': (430, 95), 'Home': (288, 118), 'Capture': (288, 138)},
}


def controls(device):
    """{control: (x, y) in texels of the picture} of device: every control the Switch pictures have (see
    tools/action_guide.py SWITCH), placed as draw() places the drawing."""
    fn, (bx0, by0, bx1, by1), places, _ = DEVICES[device]
    fx0, fy0, fx1, fy1 = FIT
    s = min((fx1 - fx0) / (bx1 - bx0), (fy1 - fy0) / (by1 - by0))
    ox = (fx0 + fx1) / 2 - (bx0 + bx1) / 2 * s
    oy = (fy0 + fy1) / 2 - (by0 + by1) / 2 * s
    named = {k: places[k] for k in ('LStick', 'RStick', 'Minus', 'Plus', 'L', 'R', 'ZL', 'ZR')}
    named.update(DETAIL[device])
    return {k: (ox + x * s, oy + y * s) for k, (x, y) in named.items()}

   # runtime/romfs.c dev_names, ov_controls.c sets


DIAMOND = 0.95   # the Pro Controller's diamonds are about this much of its controls' extent across




def draw(device):
    """(RGBA bytes of the 580 x 340 picture, {control: (x, y) in its texels}, {'CrossKey', 'ABXY': the diamond's size
    in texels}) of device ('deck', 'xbox', 'ps5'): the drawing scaled to fill TotK's box (FIT) as its Pro Controller
    does, centred in it."""
    fn, (bx0, by0, bx1, by1), places, extents = DEVICES[device]
    fx0, fy0, fx1, fy1 = FIT
    s = min((fx1 - fx0) / (bx1 - bx0), (fy1 - fy0) / (by1 - by0))
    ox = (fx0 + fx1) / 2 - (bx0 + bx1) / 2 * s
    oy = (fy0 + fy1) / 2 - (by0 + by1) / 2 * s
    p = Paint(s, ox, oy)
    fn(p)
    return (p.rgba(), {name: p.at(*xy) for name, xy in places.items()},
            {name: e * s * DIAMOND for name, e in extents.items()})


# ---- the keyboard and mouse: the page for the keyboard prompts. Its picture is drawn here once with every key; the
# game (runtime/ov_controls.c) marks the keys bound to the page's buttons and draws the lines to them as the bindings
# change, so this also gives each key's place (KEY_NAMES ids, tools/button_icons.py).
from fontTools.pens.basePen import BasePen
from fontTools.pens.transformPen import TransformPen

KEY_U, KEY_GAP = 22.0, 2.0   # a key unit and the gap between keys, in texels
# A tenkeyless keyboard: (name or None for an unlabelled key, width in units; a gap is ('', units)), each row
KEY_ROWS = [
    [('', 0)] + [('esc', 1), ('', 1)] + [(f'f{i}', 1) for i in range(1, 5)] + [('', 0.5)] +
    [(f'f{i}', 1) for i in range(5, 9)] + [('', 0.5)] + [(f'f{i}', 1) for i in range(9, 13)],
    [('grave', 1)] + [(c, 1) for c in '1234567890'] + [('minus', 1), ('equals', 1), ('backspace', 2), ('', 0.25),
                                                       ('insert', 1), ('home', 1), ('pageup', 1)],
    [('tab', 1.5)] + [(c, 1) for c in 'qwertyuiop'] + [('lbracket', 1), ('rbracket', 1), ('backslash', 1.5),
                                                       ('', 0.25), ('delete', 1), ('end', 1), ('pagedown', 1)],
    [('capslock', 1.75)] + [(c, 1) for c in 'asdfghjkl'] + [('semicolon', 1), ('apostrophe', 1), ('enter', 2.25)],
    [('lshift', 2.25)] + [(c, 1) for c in 'zxcvbnm'] + [('comma', 1), ('period', 1), ('slash', 1), ('rshift', 2.75),
                                                       ('', 1.25), ('up', 1)],
    [('lctrl', 1.25), (None, 1.25), ('lalt', 1.25), ('space', 6.25), (None, 1.25), (None, 1.25), (None, 1.25),
     ('rctrl', 1.25), ('', 0.25), ('left', 1), ('down', 1), ('right', 1)],
]
KEY_LABELS = {'esc': 'ESC', 'grave': '`', 'backspace': 'BKSP', 'tab': 'TAB', 'capslock': 'CAPS', 'enter': 'ENTER',
              'lshift': 'SHIFT', 'rshift': 'SHIFT', 'lctrl': 'CTRL', 'rctrl': 'CTRL', 'lalt': 'ALT', 'space': '',
              'insert': 'INS', 'home': 'HOME', 'pageup': 'PGUP', 'delete': 'DEL', 'end': 'END', 'pagedown': 'PGDN',
              'up': '↑', 'down': '↓', 'left': '←', 'right': '→', 'minus': '-', 'equals': '=', 'lbracket': '[',
              'rbracket': ']', 'backslash': '\\', 'semicolon': ';', 'apostrophe': "'", 'comma': ',', 'period': '.',
              'slash': '/'}
KEYBOARD_AT = (16.0, 92.0)        # the keyboard's top left corner, texels
MOUSE_AT, MOUSE_SIZE = (512.0, 176.0), (62.0, 104.0)   # the mouse's centre and size


class _Flatten(BasePen):
    """Outlines flattened to closed polygons (curves in 8 steps)."""
    def __init__(self):
        super().__init__(None)
        self.polys = []

    def _moveTo(self, pt):
        self.polys.append([pt])

    def _lineTo(self, pt):
        self.polys[-1].append(pt)

    def _curveToOne(self, a, b, c):
        p0 = self.polys[-1][-1]
        for i in range(1, 9):
            t = i / 8; u = 1 - t
            self.polys[-1].append(tuple(u ** 3 * p0[k] + 3 * u * u * t * a[k] + 3 * u * t * t * b[k] + t ** 3 * c[k]
                                        for k in (0, 1)))

    def _qCurveToOne(self, a, b):
        p0 = self.polys[-1][-1]
        for i in range(1, 9):
            t = i / 8; u = 1 - t
            self.polys[-1].append(tuple(u * u * p0[k] + 2 * u * t * a[k] + t * t * b[k] for k in (0, 1)))


def fill_polys(p, polys, lum):
    """Polygons (texels, y down) filled in grey lum, nonzero winding, 4 sub-rows a texel and the spans' coverage."""
    edges = [(a, b) for poly in polys for a, b in zip(poly, poly[1:] + poly[:1]) if a[1] != b[1]]
    if not edges:
        return
    y0 = max(int(min(min(a[1], b[1]) for a, b in edges)), 0)
    y1 = min(int(max(max(a[1], b[1]) for a, b in edges)) + 1, p.h)
    for y in range(y0, y1):
        cover = {}
        for sub in range(4):
            sy = y + (sub + 0.5) / 4
            xs = sorted((a[0] + (sy - a[1]) * (b[0] - a[0]) / (b[1] - a[1]), 1 if b[1] > a[1] else -1)
                        for a, b in edges if min(a[1], b[1]) <= sy < max(a[1], b[1]))
            winding, start = 0, None
            for x, d in xs:
                if winding == 0:
                    start = x
                winding += d
                if winding == 0:
                    for px in range(max(int(start), 0), min(int(x) + 1, p.w)):
                        c = min(x, px + 1) - max(start, px)
                        if c > 0:
                            cover[px] = cover.get(px, 0) + c / 4
        for px, c in cover.items():
            p._over(y * p.w + px, min(c, 1.0), lum)


def text(p, glyphs, s, cx, cy, cap, max_w, lum):
    """s in the game's text font (glyphs: button_icons.Glyphs), centred on (cx, cy) in texels, at most cap high and
    max_w wide."""
    parts, x, ink = [], 0.0, [1e9, 1e9, -1e9, -1e9]
    for ch in s:
        rec, b, upm, advance = glyphs.outline(ch)
        k = 1000 / upm
        parts.append((rec, k, x))
        ink = [min(ink[0], x + b[0] * k), min(ink[1], b[1] * k), max(ink[2], x + b[2] * k), max(ink[3], b[3] * k)]
        x += advance * k * 0.96
    w, h = ink[2] - ink[0], ink[3] - ink[1]
    if w <= 0 or h <= 0:
        return
    # sized by the font's capitals, not the ink, so punctuation stays punctuation-sized; centred as a capital would be
    rec, b, upm, _ = glyphs.outline('H')
    capital = (b[3] - b[1]) * 1000 / upm
    k = min(cap / capital, max_w / w)
    ox, oy = cx - (ink[0] + w / 2) * k, cy + capital / 2 * k   # font y up, texels y down; the baseline under the centre
    flat = _Flatten()
    for rec, kk, xx in parts:
        rec.replay(TransformPen(flat, (k * kk, 0, 0, -k * kk, ox + xx * k, oy)))
    fill_polys(p, flat.polys, lum)


def keyboard(glyphs):
    """(RGBA of the keyboard and mouse picture, {key name: (x0, y0, x1, y1) in texels}, the mouse's (x0, y0, x1, y1))."""
    p = Paint()
    kx, ky = KEYBOARD_AT
    width = max(sum(w for _, w in row) for row in KEY_ROWS) * KEY_U
    height = (len(KEY_ROWS) + 0.5) * KEY_U
    p.paint(('box', (kx + width / 2, ky + height / 2, width / 2 + 7, height / 2 + 7), 8.0), OUTLINE)
    p.paint(('box', (kx + width / 2, ky + height / 2, width / 2 + 4, height / 2 + 4), 6.0), BODY)
    keys = {}
    for r, row in enumerate(KEY_ROWS):
        x, y = kx, ky + r * KEY_U + (0.5 * KEY_U if r else 0)
        for name, units in row:
            w = units * KEY_U
            if name != '':
                x0, y0, x1, y1 = x + KEY_GAP / 2, y + KEY_GAP / 2, x + w - KEY_GAP / 2, y + KEY_U - KEY_GAP / 2
                cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
                p.paint(('box', (cx, cy, hw, hh), 3.0), DARK)
                p.paint(('box', (cx, cy - 1, hw - 1.5, hh - 2), 2.5), BUTTON)
                if name:
                    keys[name] = (x0, y0, x1, y1)
                    label = KEY_LABELS.get(name, name.upper())
                    if label:
                        try:
                            text(p, glyphs, label, cx, cy - 1, (8.5 if len(label) == 1 else 6.0), w - 7, DARK)
                        except (KeyError, ZeroDivisionError):
                            pass
            x += w
    # the mouse: its body, the left and right buttons split by the wheel, two side buttons on its left
    mx, my = MOUSE_AT
    mw, mh = MOUSE_SIZE
    p.paint(('box', (mx, my, mw / 2 + 3, mh / 2 + 3), mw / 2 + 3), OUTLINE)
    p.paint(('box', (mx, my, mw / 2, mh / 2), mw / 2), BODY)
    split = my - mh * 0.08
    keys['mouse_l'] = (mx - mw / 2 + 4, my - mh / 2 + 4, mx - 2, split)
    keys['mouse_r'] = (mx + 2, my - mh / 2 + 4, mx + mw / 2 - 4, split)
    keys['mouse_m'] = (mx - 4, my - mh / 2 + 18, mx + 4, my - mh / 2 + 40)
    keys['mouse_x1'] = (mx - mw / 2 - 2, my + 4, mx - mw / 2 + 4, my + 18)
    keys['mouse_x2'] = (mx - mw / 2 - 2, my - 14, mx - mw / 2 + 4, my)
    for name in ('mouse_l', 'mouse_r'):
        x0, y0, x1, y1 = keys[name]
        p.paint(('box', ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2), 6.0), BUTTON)
    for name in ('mouse_m', 'mouse_x1', 'mouse_x2'):
        x0, y0, x1, y1 = keys[name]
        p.paint(('box', ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2), 2.5), DARK)
        p.paint(('box', ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - 1.2, (y1 - y0) / 2 - 1.2), 2.0), BUTTON)
    return p.rgba(), keys, (mx - mw / 2, my - mh / 2, mx + mw / 2, my + mh / 2)
