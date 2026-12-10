import argparse
import math
import os
import random
import time

import numpy as np
import pygame as pg

TAU = math.tau
CHARS = " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
G_V, G_F, G_B, G_H = CHARS.index('|'), CHARS.index('/'), CHARS.index('\\'), CHARS.index('-')
CELL_W = {1: 12, 2: 8, 3: 6}


HU, HB, TILT, IR = .40, .34, .03, .27
MX, MY = .50, .22
LX, LY, LZ = -.42, -.52, .74


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def hash2(x, y):
    h = np.sin(x * 127.1 + y * 311.7) * 43758.5453
    return h - np.floor(h)


def vnoise(x, y, period=None):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    xi, yi = np.floor(x), np.floor(y)
    xf, yf = x - xi, y - yi
    u, v = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf)
    x0, x1 = xi, xi + 1
    if period:
        x0, x1 = np.mod(x0, period), np.mod(x1, period)
    a, b = hash2(x0, yi), hash2(x1, yi)
    c, d = hash2(x0, yi + 1), hash2(x1, yi + 1)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def fbm(x, y):
    return (vnoise(x, y) * .5 + vnoise(x * 2.03, y * 2.03) * .25
            + vnoise(x * 4.1, y * 4.1) * .125 + vnoise(x * 8.2, y * 8.2) * .0625)


def q_(x):
    return np.clip(1 - x * x, 0, None)


def up_full(x):
    return -HU * q_(x) ** .7 * (1 - .12 * x) - TILT * x


def lo_full(x):
    return HB * q_(x) ** .8 * (1 + .12 * x) - TILT * x


def lid_closed(x):
    return HB * .42 * q_(x) ** .8 - TILT * x


def slope_glyph(s, aspect):
    k = s * aspect
    return np.where(np.abs(k) > 2.4, G_H, np.where(k > .55, G_F, np.where(k < -.55, G_B, G_V)))


def build_iris(NA=512, NT=64):
    g = (np.arange(NA) / NA)[:, None]
    tt = (np.arange(NT) / (NT - 1))[None, :]
    z = np.zeros_like(g)
    coll = .36 + .14 * (vnoise(g * 12, z + .5, 12) - .5) + .06 * (vnoise(g * 44, z + 3.3, 44) - .5)
    f = vnoise(g * 170, tt * 2.2, 170) * .55 + vnoise(g * 64, tt * 1.3 + 7, 64) * .45
    f2 = vnoise(g * 260, tt * 3 + 2, 260)
    inner = sm(coll + .035, coll - .035, tt)
    fi = f * .7 + f2 * .3

    R = mix(mix(120, 205, f), mix(205, 252, fi), inner)
    G = mix(mix(125, 200, f), mix(180, 238, fi), inner)
    B = mix(mix(95, 160, f), mix(70, 125, fi), inner)
    ridge = np.exp(-((tt - coll) / .03) ** 2) * (.55 + .45 * f2)
    R, G, B = mix(R, 255, ridge * .5), mix(G, 245, ridge * .5), mix(B, 185, ridge * .5)
    crypt = sm(.6, .76, vnoise(g * 30, tt * 5 + 11, 30)) * (1 - inner) * sm(coll + .02, coll + .1, tt) * sm(.95, .78, tt)
    k = (1 - .6 * crypt) * (.62 + .75 * f * (.55 + .45 * f2))

    rv = sm(.66, .8, vnoise(g * 55, tt * .6 + 5, 55)) * sm(.4, .95, tt)
    R, G, B = mix(R, 190, rv * .9), mix(G, 22, rv * .9), mix(B, 24, rv * .9)
    ruff = sm(.1, 0, tt) * .85
    R, G, B = mix(R, 40, ruff), mix(G, 14, ruff), mix(B, 10, ruff)
    lim = sm(.8, 1, tt)
    k = k * (1 - .75 * lim)
    tex = np.stack([R * k, G * k, B * k], -1).astype(np.float32)
    ruf = (vnoise(np.arange(NA) / NA * 36, np.full(NA, 4.2), 36) * .6
           + vnoise(np.arange(NA) / NA * 90, np.full(NA, 8.1), 90) * .4)
    return tex, ruf


def gen_veins(seed=9):
    R = random.Random(seed)
    out = []

    def walk(x, y, a, length, w, d, al):
        pts, st = [(x, y, w)], .016
        n = max(2, round(length / st))
        for k in range(n):
            a += (R.random() - .5) * .6
            tc = math.atan2(-y * 1.6, -x)
            a += math.atan2(math.sin(tc - a), math.cos(tc - a)) * .07
            x += math.cos(a) * st
            y += math.sin(a) * st * .75
            w *= .982
            pts.append((x, y, w))
            if math.hypot(x, y * 1.3) < IR * 1.07:
                break
            if d < 3 and R.random() < .06:
                walk(x, y, a + (R.choice((-1, 1))) * (.4 + R.random() * .7),
                     length * (.3 + R.random() * .4) * (1 - k / n), w * .62, d + 1, al * .9)
        out.append((pts, al))

    for k in range(28):
        s = 1 if k % 2 else -1
        x, y = s * (.95 + R.random() * .6), (R.random() - .5) * 1.0
        walk(x, y, math.atan2(-y, -x) + (R.random() - .5) * .6, .6 + R.random() * .8, .009 + R.random() * .011, 0, 1)
    for k in range(12):
        x, y = (R.random() * 2 - 1) * .95, R.choice((-1, 1)) * (.4 + R.random() * .3)
        walk(x, y, math.atan2(-y, -x) + (R.random() - .5) * .8, .3 + R.random() * .4, .005 + R.random() * .006, 1, .9)
    for k in range(80):
        x, y = (R.random() * 2 - 1) * 1.6, (R.random() * 2 - 1) * .65
        if math.hypot(x, y * 1.3) < IR * 1.2:
            continue
        walk(x, y, R.random() * TAU, .04 + R.random() * .14, .0025 + R.random() * .002, 3, .7)
    return out


def gen_lashes(seed=77):
    R = random.Random(seed)
    up, lo = [], []
    for k in range(110):
        x0 = -.9 + 1.88 * (k / 110) + (R.random() - .5) * .012
        if x0 > .985 or R.random() < .33:
            continue
        ln = (.04 + .09 * float(sm(-.95, .35, x0)) * (1 - .45 * float(sm(.7, 1, x0)))) * (.6 + .7 * R.random())
        s = .12 + .95 * x0 + (R.random() - .5) * .45
        up.append((x0, ln, s, (1 if s >= 0 else -1) * (.8 + 1.6 * R.random())))
    for k in range(40):
        x0 = -.72 + 1.66 * (k / 40) + (R.random() - .5) * .02
        if x0 > .97 or R.random() < .4:
            continue
        ln = (.02 + .035 * float(sm(-.6, .6, x0))) * (.6 + .8 * R.random())
        s = .1 + .8 * x0 + (R.random() - .5) * .4
        lo.append((x0, ln, s, (1 if s >= 0 else -1) * (.5 + R.random())))
    return np.array(up, np.float64), np.array(lo, np.float64)


WOUNDS = [
    ([(.30, -.86), (.55, -.74), (.80, -.66), (1.05, -.52), (1.30, -.44)], 7),
    ([(-1.30, .50), (-1.05, .62), (-.80, .70), (-.55, .80), (-.30, .86)], 6),
    ([(-1.20, -.28), (-1.08, -.42), (-.98, -.58)], 3),
    ([(.62, .62), (.78, .74), (.98, .80)], 0),
]


class Eye:
    def __init__(self, size, detail=2, glow=True):
        self.detail, self.glow = detail, glow
        self.iris, self.ruf = build_iris()
        self.veins = gen_veins()
        self.lash_up, self.lash_lo = gen_lashes()
        self.font_cache = {}

        self.gx = self.gy = 0.0
        self.tx = self.ty = None
        self.dart = (0.0, 0.0)
        self.next_dart = 0.0
        self.glance_until = -1.0
        self.next_glance = 12.0
        self.glance = (0.0, 0.0)
        self.agit = .2
        self.provoke = 0.0
        self.pupil = .16
        self.phase = 0.0
        self.blink_t = -1.0
        self.next_blink = 9.0
        self.twitch_t = -1.0
        self.next_twitch = 3.0
        self.last_mouse = None
        self.t = 0.0
        self.drips = []
        self.resize(size)
        for k in range(7):
            self.drips.append(self.new_drip(first=True))


    def resize(self, size):
        self.sw, self.sh = size
        cw = CELL_W[self.detail]
        ch = max(6, round(cw * 1.75))
        self.cw, self.ch = cw, ch
        self.cols = math.ceil(self.sw / cw)
        self.rows = math.ceil(self.sh / ch)
        self.pw, self.ph = self.cols * cw, self.rows * ch
        self.cx, self.cy = self.sw / 2, self.sh * .48
        self.W = min(self.sw * (.46 if self.sw < self.sh else .40), self.sh * .86)
        self.cellx, self.celly = cw / self.W, ch / self.W
        self.aspect = self.celly / self.cellx
        self.xs = ((np.arange(self.cols) + .5) * cw - self.cx) / self.W
        self.ys = ((np.arange(self.rows) + .5) * ch - self.cy) / self.W
        self.X, self.Y = np.meshgrid(self.xs, self.ys, indexing='ij')
        cs = np.nonzero(np.abs(self.xs) < 1.25)[0]
        rs = np.nonzero((self.ys > -.9) & (self.ys < .75))[0]
        self.c0, self.c1 = (cs[0], cs[-1] + 1) if len(cs) else (0, 0)
        self.r0, self.r1 = (rs[0], rs[-1] + 1) if len(rs) else (0, 0)
        self.Xb = self.X[self.c0:self.c1, self.r0:self.r1]
        self.Yb = self.Y[self.c0:self.c1, self.r0:self.r1]
        self.dither = ((hash2(np.arange(self.cols)[:, None] * 1.0, np.arange(self.rows)[None, :] * 1.0) - .5) * .045)
        self.nn = fbm(self.X * 16 + 1, self.Y * 16 - 3)
        self.stain = np.zeros((self.cols, self.rows), np.float32)
        self.build_atlas()
        self.build_vein_tex()
        self.build_static()
        self.gray = pg.Surface((self.pw, self.ph), depth=8)
        self.gray.set_palette([(i, i, i) for i in range(256)])
        self.small = pg.Surface((self.cols, self.rows))
        self.small_glow = pg.Surface((self.cols, self.rows))

    def get_font(self, size):
        if size not in self.font_cache:
            f = None
            for name in ("dejavusansmono", "menlo", "consolas", "couriernew", "liberationmono", "monospace"):
                path = pg.font.match_font(name, bold=True)
                if path:
                    f = pg.font.Font(path, size)
                    break
            self.font_cache[size] = f or pg.font.Font(None, size)
        return self.font_cache[size]

    def build_atlas(self):
        cw, ch = self.cw, self.ch
        size = 6
        while size < 200 and self.get_font(size + 1).size("M")[0] <= cw:
            size += 1
        size = min(size, int(ch * 1.05))
        font = self.get_font(size)
        atl = np.zeros((len(CHARS), cw, ch), np.uint8)
        for i, c in enumerate(CHARS):
            if c == ' ':
                continue
            s = font.render(c, True, (255, 255, 255))
            a = pg.surfarray.array_alpha(s)
            w, h = a.shape
            ox, oy = (cw - w) // 2, (ch - h) // 2
            sx0, sy0 = max(0, -ox), max(0, -oy)
            dx0, dy0 = max(0, ox), max(0, oy)
            ww, hh = min(w - sx0, cw - dx0), min(h - sy0, ch - dy0)
            atl[i, dx0:dx0 + ww, dy0:dy0 + hh] = a[sx0:sx0 + ww, sy0:sy0 + hh]
        atl = (255 * (atl / 255.0) ** .55).astype(np.uint8)
        self.atlas = atl
        cov = atl.reshape(len(CHARS), -1).mean(1)
        keep = [i for i in range(len(CHARS)) if i == 0 or CHARS[i] not in "|/\\-_"]
        keep.sort(key=lambda i: cov[i])
        cv = cov[keep]
        target = np.arange(256) / 255 * cv[-1]
        idx = np.abs(cv[None, :] - target[:, None]).argmin(1)
        self.lut = np.array(keep)[idx].astype(np.int16)
        self.lut[0] = 0

    def build_vein_tex(self):
        self.tsx, self.tsy = 1 / self.cellx, 1 / self.celly
        self.TX0, self.TY0 = -1.8, -.9
        TW, TH = int(3.6 * self.tsx) + 2, int(1.8 * self.tsy) + 2
        S = 6
        surf = pg.Surface((TW * S, TH * S))
        surf.fill((0, 0, 0))
        for pts, al in self.veins:
            col = (int(255 * al), 0, 0)
            for (x0, y0, _), (x1, y1, w) in zip(pts, pts[1:]):
                p0 = ((x0 - self.TX0) * self.tsx * S, (y0 - self.TY0) * self.tsy * S)
                p1 = ((x1 - self.TX0) * self.tsx * S, (y1 - self.TY0) * self.tsy * S)
                pg.draw.line(surf, col, p0, p1, max(1, round(w * self.tsx * S)))
        small = pg.transform.smoothscale(surf, (TW, TH))
        self.vt = np.clip(pg.surfarray.array3d(small)[:, :, 0] / 255 * 1.35, 0, 1).astype(np.float32)
        gx = self.TX0 + (np.arange(TW) + .5)[:, None] / self.tsx
        gy = self.TY0 + (np.arange(TH) + .5)[None, :] / self.tsy
        n = fbm(gx * 7 + 2, gy * 7)
        d1 = np.hypot((gx - .62) / 1, (gy - .12) / .7)
        d2 = np.hypot((gx + .58) / 1, (gy - .18) / .8)
        d3 = np.hypot(gx / 1.2, (gy - .3) / .5)
        ring = sm(IR * 1.75, IR * 1.12, np.hypot(gx, gy)) * sm(0, .2, gy) * sm(.35, .6, n)
        h = np.maximum(sm(0, .07, .17 - d1 + (n - .5) * .2), sm(0, .05, .095 - d2 + (n - .5) * .12) * .9)
        h = np.maximum(h, sm(0, .04, .06 - d3 + (n - .5) * .08) * .7)
        self.ht = np.clip(np.maximum(h, ring * .55), 0, 1).astype(np.float32)
        self.TW, self.TH = TW, TH

    def samp(self, T, x, y):
        u = np.clip((x - self.TX0) * self.tsx - .5, 0, self.TW - 1.001)
        v = np.clip((y - self.TY0) * self.tsy - .5, 0, self.TH - 1.001)
        x0, y0 = u.astype(np.int32), v.astype(np.int32)
        fx, fy = u - x0, v - y0
        return ((T[x0, y0] * (1 - fx) + T[x0 + 1, y0] * fx) * (1 - fy)
                + (T[x0, y0 + 1] * (1 - fx) + T[x0 + 1, y0 + 1] * fx) * fy)

    def build_static(self):
        X, Y = self.X, self.Y
        ax = np.abs(X)
        e = np.sqrt((X / 1.6) ** 2 + ((Y + .05) / 1.05) ** 2)
        vig = sm(1.42, .45, e)
        n1 = fbm(X * 11 + 3, Y * 11 + 9)
        n3 = fbm(X * 2.2 - 4, Y * 2.2 + 1)
        rid = 1 - np.abs(2 * fbm(X * 5 - 5, Y * 5 + 2) - 1)
        rid2 = 1 - np.abs(2 * fbm(X * 7 + 11, Y * 7 - 6) - 1)
        R = np.full(X.shape, 138.0)
        G = np.full(X.shape, 120.0)
        B = np.full(X.shape, 118.0)
        bruise = sm(1.3, .55, np.hypot(X, Y * 1.45)) * (.55 + .45 * n3)
        R, G, B = mix(R, 96, bruise * .72), mix(G, 46, bruise * .72), mix(B, 66, bruise * .72)
        infl = sm(.78, .38, np.hypot(X * .74, Y * 1.9)) * (.7 + .3 * n3)
        R, G, B = mix(R, 196, infl * .75), mix(G, 56, infl * .75), mix(B, 52, infl * .75)
        bv = sm(.955, .99, rid) * .55
        R, G, B = mix(R, 105, bv), mix(G, 100, bv), mix(B, 140, bv)
        cap = sm(.96, .995, rid2) * .8 * sm(1.4, .5, e)
        R, G, B = mix(R, 150, cap), mix(G, 14, cap), mix(B, 26, cap)
        sh = .8 + .22 * (-X * .22 - Y * .38)
        sh = sh + .13 * np.exp(-((Y + .62) / .13) ** 2) * (1 - .4 * X * X)
        sh = sh * (1 - .22 * np.exp(-((Y - (up_full(np.clip(X, -1, 1)) - .26)) / .07) ** 2) * sm(1.3, .2, ax))
        lf = lo_full(np.clip(X, -1, 1))
        below = Y > 0
        ytt = lf + .26 + .05 * X
        sh = sh * np.where(below, 1 - .36 * np.exp(-((Y - ytt) / .05) ** 2) * sm(1.2, .1, ax), 1)
        wr = sm(.86, .97, 1 - np.abs(2 * vnoise(X * 4.5 + 9, Y * 70) - 1)) * sm(lf + .05, lf + .09, Y) * sm(lf + .34, lf + .17, Y)
        sh = sh * np.where(below & (ax < 1.1), 1 - .26 * wr, 1)
        ox, oy = X - 1.03, Y + .03
        od = np.hypot(ox, oy)
        cf = sm(.88, .97, 1 - np.abs(2 * vnoise(np.arctan2(oy, ox) * 9 + 3, od * 2.5) - 1)) * sm(.04, .1, od) * sm(.5, .25, od)
        sh = sh * np.where(ox > -.05, 1 - .3 * cf, 1)
        m = (.8 + .34 * n1) * sh * vig
        R, G, B = R * m, G * m, B * m
        v2 = .5 + .5 * vig
        ov = np.full(X.shape, -1, np.int16)


        yb = -.76 - .08 * np.clip(1 - ((X - .2) / 1.2) ** 2, 0, None)
        th = (.055 * (1 - sm(.5, 1.25, X)) + .012) * sm(-1.05, -.85, X)
        ac = Y - yb
        inb = (th > 0) & (np.abs(ac) < th)
        h0 = 1 - (ac / np.maximum(th, 1e-6)) ** 2
        kk = mix(.55, 3, sm(-.8, .9, X))
        qq = (X + ac * kk) * 160 / np.sqrt(1 + kk * kk)
        hair = inb & (vnoise(qq, ac * 14 + X * 3) > .62 - .28 * h0)
        lit = np.where(hash2(np.floor(qq), 7.0) > .7, 1.7, 1.0)
        R = np.where(hair, 52 * lit * vig, np.where(inb, R * .8, R))
        G = np.where(hair, 32 * lit * vig, np.where(inb, G * .8, G))
        B = np.where(hair, 30 * lit * vig, np.where(inb, B * .8, B))
        ov = np.where(hair, slope_glyph(kk, self.aspect), ov).astype(np.int16)


        self.wound_bottoms = []
        for pts, nst in WOUNDS:
            P = np.array(pts)
            seg = P[1:] - P[:-1]
            sl = np.hypot(seg[:, 0], seg[:, 1])
            cum = np.concatenate([[0], np.cumsum(sl)])
            total = cum[-1]
            best = np.full(X.shape, 9.0)
            along = np.zeros(X.shape)
            tang = np.zeros(X.shape)
            for k in range(len(seg)):
                dx, dy = seg[k]
                t = np.clip(((X - P[k, 0]) * dx + (Y - P[k, 1]) * dy) / (sl[k] ** 2), 0, 1)
                d = np.hypot(P[k, 0] + dx * t - X, P[k, 1] + dy * t - Y)
                closer = d < best
                best = np.where(closer, d, best)
                along = np.where(closer, cum[k] + t * sl[k], along)
                tang = np.where(closer, math.atan2(dy, dx), tang)
            s = along / total
            w = .032 * np.sin(np.pi * np.clip(s, 0, 1)) ** .6 + .003
            jag = (vnoise(along * 60, 3.0) - .5) * .008
            d = best + jag
            core = d < w
            depth = np.clip(1 - d / w, 0, 1)
            wr_, wg, wb = mix(205, 60, depth ** .7), mix(38, 0, depth ** .7), mix(40, 6, depth ** .7)
            glint = core & (hash2(X * 300, Y * 300) > .93) & (depth > .3)
            wr_, wg, wb = np.where(glint, 255, wr_), np.where(glint, 150, wg), np.where(glint, 150, wb)
            marg = sm(w + .05, w, d) * (~core)
            R = np.where(core, wr_ * v2, mix(R, 215 * v2, marg * .85))
            G = np.where(core, wg * v2, mix(G, 62 * v2, marg * .85))
            B = np.where(core, wb * v2, mix(B, 60 * v2, marg * .85))
            if nst:
                sp = total / (nst + 1)
                ds = np.abs(np.mod(along + sp / 2, sp) - sp / 2)
                thread = (ds < max(.007, self.cellx * .6)) & (d < w + .028) & (along > sp * .5) & (along < total - sp * .5)
                R, G, B = np.where(thread, 34, R), np.where(thread, 26, G), np.where(thread, 34, B)
                ov = np.where(thread, slope_glyph(np.tan(tang), self.aspect), ov).astype(np.int16)

            for k in range(1, len(pts) - 1):
                self.wound_bottoms.append((pts[k][0], pts[k][1] + .02))


        rnd = random.Random(5)
        for k in range(46):
            while True:
                x, y = rnd.uniform(-1.5, 1.5), rnd.uniform(-.85, 1.0)
                if not (abs(x) < 1.05 and -.5 < y < .45):
                    break
            r = rnd.uniform(.006, .03)
            drops = [(x, y, r)]
            a = rnd.uniform(0, TAU)
            for j in range(rnd.randint(2, 7)):
                dd = r * rnd.uniform(1.4, 4)
                drops.append((x + math.cos(a + rnd.uniform(-.4, .4)) * dd, y + math.sin(a + rnd.uniform(-.4, .4)) * dd, r * rnd.uniform(.15, .45)))
            for (px_, py_, pr) in drops:
                dd = np.hypot((X - px_), (Y - py_) * 1.0)
                cov = sm(pr, pr * .7, dd)
                fresh = rnd.random() < .4
                cr, cg, cb = (170, 8, 14) if fresh else (92, 6, 9)
                R, G, B = mix(R, cr * v2, cov), mix(G, cg * v2, cov), mix(B, cb * v2, cov)

        self.SR, self.SG, self.SB = R, G, B
        self.SOV = ov


    def new_drip(self, first=False, x=None, y=None, wound=False):
        if x is None:
            if random.random() < .3 and self.wound_bottoms:
                x, y = random.choice(self.wound_bottoms)
                wound = True
            else:
                x = random.uniform(-.75, .75)
                y = float(lo_full(np.array(x))) + .012
        return dict(x0=x, y0=y, st=0, r=0.0, rmax=random.uniform(.012, .022), yh=y, v=0.0, age=0.0,
                    yend=y + random.uniform(.35, 1.3), ph=random.uniform(0, 6), amp=random.uniform(.005, .016),
                    wait=(random.uniform(0, 3) if first else random.uniform(.3, 2.5)), seed=random.uniform(0, 99),
                    wound=wound)

    def drip_x(self, d, y):
        s = y - d['y0']
        return d['x0'] + d['amp'] * math.sin(s * 9 + d['ph']) + .005 * math.sin(s * 31 + d['ph'] * 2)


    def provoke_now(self):
        self.provoke = 1.0
        self.agit = min(1.0, self.agit + .6)
        self.twitch_t = self.t
        for k in range(3):
            d = self.new_drip()
            d['wait'] = random.uniform(0, .4)
            self.drips.append(d)


    def update(self, dt, mouse, focused):
        self.t += dt
        t = self.t
        if mouse and focused:
            if self.last_mouse:
                sp = math.hypot(mouse[0] - self.last_mouse[0], mouse[1] - self.last_mouse[1]) / max(dt, 1e-3) / self.W
                self.agit = min(1.0, self.agit + sp * dt * .05)
            self.last_mouse = mouse
            dx, dy = mouse[0] - self.cx, mouse[1] - self.cy
            if t > self.next_glance and self.glance_until < t:
                self.glance_until = t + random.uniform(.25, .45)
                self.glance = (random.choice((-1, 1)) * random.uniform(.8, 1.6) * self.W, random.uniform(-.5, .5) * self.W)
                self.next_glance = t + random.uniform(9, 18)
            if t < self.glance_until:
                dx, dy = self.glance
        else:
            self.last_mouse = None
            if t > self.next_dart:
                self.dart = (random.uniform(-1.4, 1.4) * self.W, random.uniform(-.7, .7) * self.W)
                self.next_dart = t + random.uniform(.15, .55)
                self.agit = max(self.agit, .45)
            dx, dy = self.dart
        self.agit = max(.15, self.agit - dt * .25)
        self.provoke *= math.exp(-dt * 1.2)
        tgx = MX * math.tanh(dx / (self.W * 1.05))
        tgy = MY * math.tanh(dy / (self.W * .62))
        k = 1 - math.exp(-dt * 26)
        self.gx += (tgx - self.gx) * k
        self.gy += (tgy - self.gy) * k
        trem = .003 + .012 * self.agit
        self.ix = self.gx + trem * math.sin(t * 41) + trem * .5 * math.sin(t * 67 + 1)
        self.iy = self.gy + trem * .6 * math.sin(t * 53 + 2)

        dist = math.hypot(dx, dy) / self.W
        want = .14 + .2 * sm(1.0, .1, dist) + .12 * self.agit + .45 * self.provoke
        self.pupil += (float(want) - self.pupil) * (1 - math.exp(-dt * (9 if want > self.pupil else 3)))

        bpm = 72 + 100 * self.agit
        self.phase += dt * bpm / 60 * TAU
        self.pulse = 1 + .4 * max(0.0, math.sin(self.phase)) ** 14 + .18 * max(0.0, math.sin(self.phase - 1)) ** 14


        if self.blink_t < 0 and t > self.next_blink:
            self.blink_t = t
            self.next_blink = t + random.uniform(8, 18)
        self.open = 1.0
        if self.blink_t >= 0:
            p = (t - self.blink_t) / .38
            if p >= 1:
                self.blink_t = -1
            else:
                self.open = float(1 - sm(0, 1, p / .35)) if p < .35 else float(sm(0, 1, (p - .45) / .55)) if p > .45 else 0.0
        self.open *= 1 + .06 * self.agit + .08 * self.provoke
        if t > self.next_twitch and self.twitch_t < t - 1:
            self.twitch_t = t
            self.next_twitch = t + random.uniform(1.5, 6) * (1.4 - self.agit)
        tw = t - self.twitch_t
        self.twitch = (math.exp(-tw * 3) * (.6 + .6 * self.provoke)) if 0 <= tw < 1.2 else 0.0

        for d in self.drips:
            if d['wait'] > 0:
                d['wait'] -= dt
                continue
            if d['st'] == 0:
                d['r'] += dt * .007
                if d['r'] >= d['rmax']:
                    d['st'], d['v'] = 1, .01
            elif d['st'] == 1:
                stick = vnoise(t * 1.5, d['seed']) > .32
                d['v'] = min(.3, max(.004, d['v'] + dt * (.13 if stick else -.2)))
                d['yh'] += d['v'] * dt
                d['r'] = max(.007, d['r'] - dt * .0011)
                if d['yh'] >= d['yend']:
                    d['st'] = 2
            else:
                d['age'] += dt
        keep = [d for d in self.drips if d['st'] < 2 or d['age'] < 10]
        while len(keep) < 7:
            keep.append(self.new_drip())
        self.drips = keep
        self.stain *= math.exp(-dt / 120)


    def mark(self, xs, ys, R, G, B, OV, glyph, col, a):
        c = np.floor((self.cx + np.asarray(xs) * self.W) / self.cw).astype(int)
        r = np.floor((self.cy + np.asarray(ys) * self.W) / self.ch).astype(int)
        ok = (c >= 0) & (r >= 0) & (c < self.cols) & (r < self.rows)
        c, r = c[ok], r[ok]
        a = np.broadcast_to(a, ok.shape)[ok]
        R[c, r] = mix(R[c, r], col[0], a)
        G[c, r] = mix(G[c, r], col[1], a)
        B[c, r] = mix(B[c, r], col[2], a)
        if glyph is not None:
            gl = np.broadcast_to(glyph, ok.shape)[ok]
            sel = a > .5
            OV[c[sel], r[sel]] = gl[sel]
        return c, r

    def render(self, screen):
        st = np.minimum(self.stain, .85)
        R = mix(self.SR, 96, st)
        G = mix(self.SG, 7, st)
        B = mix(self.SB, 10, st)
        OV = self.SOV.copy()
        Rb, Gb, Bb = R[self.c0:self.c1, self.r0:self.r1], G[self.c0:self.c1, self.r0:self.r1], B[self.c0:self.c1, self.r0:self.r1]
        Xb, Yb = self.Xb, self.Yb
        xs = self.xs[self.c0:self.c1]
        qx = q_(xs)
        op, gy = self.open, self.gy
        tw_amp = self.twitch * .014 * np.sin(self.t * 62) * np.exp(-((xs - .25) / .35) ** 2)
        top_c = mix(lid_closed(xs), up_full(xs) + gy * .35 * qx - .03 * self.agit * qx + tw_amp, min(op, 1.0)) - (max(op, 1) - 1) * .3 * qx
        bot_c = mix(lid_closed(xs), lo_full(xs) + gy * .18 * qx + .4 * tw_amp, .3 + .7 * min(op, 1.0))
        outside = np.abs(xs) >= 1
        top_c = np.where(outside, -TILT * xs, top_c)
        bot_c = np.where(outside, -TILT * xs, bot_c)
        topb = np.broadcast_to(top_c[:, None], Xb.shape)
        botb = np.broadcast_to(bot_c[:, None], Xb.shape)


        bp_c = np.zeros_like(xs)
        for d in self.drips:
            if d['wait'] <= 0 and not d['wound']:
                fade = 1 - d['age'] / 10 if d['st'] == 2 else 1
                bp_c = np.maximum(bp_c, sm(.07, 0, np.abs(xs - d['x0'])) * fade * min(1, d['r'] / .008))
        bp_c = np.maximum(bp_c, .35)
        bpb = np.broadcast_to(bp_c[:, None], Xb.shape)

        ins = (np.abs(Xb) < 1) & (Yb > topb) & (Yb < botb)
        if ins.any():
            x, y, tp, bt = Xb[ins], Yb[ins], topb[ins], botb[ins]
            nn = self.nn[self.c0:self.c1, self.r0:self.r1][ins]
            ax = np.abs(x)
            ao = (.22 + .78 * sm(0, .13, y - tp)) * (.5 + .5 * sm(0, .06, bt - y)) * (.6 + .4 * sm(1, .72, ax))
            ex, ey = x - self.ix, y - self.iy
            m = math.hypot(self.gx, self.gy * 1.3)
            fc = 1 - .5 * m
            ux, uy = (self.gx / m, self.gy * 1.3 / m) if m > 1e-4 else (1.0, 0.0)
            al = (ex * ux + ey * uy) / fc
            pp = -ex * uy + ey * ux
            eu, ev = al * ux - pp * uy, al * uy + pp * ux
            rr = np.hypot(eu, ev)
            nz = np.sqrt(np.clip(1 - .8 * (x * x + y * y), 0, None))
            dif = np.clip(.9 * (x * LX + y * LY) + nz * LZ, 0, None)


            v = np.clip(self.samp(self.vt, ex, ey) * self.pulse * (1 + .3 * self.agit), 0, 1)
            h = self.samp(self.ht, ex, ey)
            dd = np.hypot(ex * .95, ey * 1.5)
            red = np.clip(.05 + .36 * sm(.42, 1.2, dd) + .12 * (1 - ao) + .1 * self.agit, 0, 1)
            n = .95 + .08 * nn
            sr, sg, sb = mix(236, 225, red) * n, mix(220, 120, red) * n, mix(206, 112, red) * n
            vv = v * .95
            sr, sg, sb = mix(sr, mix(220, 140, v), vv), mix(sg, mix(50, 0, v), vv), mix(sb, mix(52, 12, v), vv)
            hp = h * (.85 + .15 * self.pulse)
            sr, sg, sb = mix(sr, 178 - 70 * h, hp), mix(sg, 6, hp), mix(sb, 12, hp)
            ls = sm(IR * 1.12, IR, rr)
            sr, sg, sb = sr * (1 - .26 * ls), sg * (1 - .22 * ls), sb * (1 - .12 * ls)
            shd = (.36 + .64 * dif) * ao
            sn = .16 * np.exp(-((x + .42) ** 2 / .03 + (y + .1) ** 2 / .012)) * ao
            sr, sg, sb = sr * shd + 255 * sn, sg * shd + 255 * sn, sb * shd + 255 * sn


            ang = np.mod(np.arctan2(ev, eu) / TAU, 1)
            ai = (ang * 512).astype(np.int32) % 512
            P = IR * self.pupil * (1 + .07 * (self.ruf[ai] - .5))
            tt = np.clip((rr - P) / (IR - P), 0, 1)
            ti = np.clip((tt * 63 + .5).astype(np.int32), 0, 63)
            ic = self.iris[ai, ti]
            ish = (.98 + .55 * sm(-.3, 1, -(eu * LX + ev * LY) / (IR * .75))) * ao * (.85 + .15 * dif)
            in_iris = rr < IR
            in_pupil = rr < P
            r_ = np.where(in_iris, np.where(in_pupil, 6, ic[:, 0] * ish), sr)
            g_ = np.where(in_iris, np.where(in_pupil, 2, ic[:, 1] * ish), sg)
            b_ = np.where(in_iris, np.where(in_pupil, 2, ic[:, 2] * ish), sb)


            HX, HY = self.gx * .8 - .10, self.gy * .8 - .11
            hx, hy = x - HX, y - HY
            qh = (hx / .045) ** 4 + (hy / .037) ** 4
            s = sm(1.2, .55, qh)
            d2 = ((x - (self.gx * .8 + .09)) / .016) ** 2 + ((y - (self.gy * .8 + .1)) / .014) ** 2
            s = np.maximum(s, .6 * sm(1, .3, d2)) + .1 * np.exp(-(hx * hx + hy * hy) / .01)
            s = np.clip(s, 0, 1) * (.55 + .45 * ao) * (rr < IR * 1.12)
            r_, g_, b_ = mix(r_, 255, s), mix(g_, 246, s), mix(b_, 240, s)


            kd = ((x + .95) / .085) ** 2 + ((y - .03) / .075) ** 2
            car = kd < 1
            bump = np.sqrt(np.clip(1 - kd, 0, 1))
            csh = (.45 + .55 * bump) * ao
            r_ = np.where(car, (190 + 40 * nn) * csh, r_)
            g_ = np.where(car, (40 + 30 * nn) * csh, g_)
            b_ = np.where(car, (50 + 22 * nn) * csh, b_)


            dm = bt - y
            wv = sm(.026, .004, dm)
            bpi = bpb[ins]
            r_, g_, b_ = mix(r_, 150, wv * bpi), mix(g_, 8, wv * bpi), mix(b_, 12, wv * bpi)
            spec = (dm < .007) * .55 * sm(.6, -.4, x)
            r_, g_, b_ = mix(r_, 255, spec), mix(g_, 200, spec), mix(b_, 200, spec)
            Rb[ins], Gb[ins], Bb[ins] = r_, g_, b_


        lid = (~ins) & (np.abs(Xb) < 1.06)
        up = lid & (Yb <= topb)
        if up.any():
            x, y, tp = Xb[up], Yb[up], topb[up]
            du = tp - y
            q = q_(x)
            uf = up_full(np.clip(x, -1, 1)) + gy * .35 * q
            cy_ = uf - .13 * q ** .6 + (tp - uf) * .3
            d = y - cy_
            f = 1 - .6 * sm(-.004, .006, d) * sm(.05, .006, d)
            f = f * np.where(d < -.005, 1.05 + .06 * sm(-.005, -.06, d), 1) * (.8 + .2 * sm(0, .05, du))
            r_, g_, b_ = Rb[up] * f, Gb[up] * f, Bb[up] * f
            inside = np.abs(x) < 1
            rim = (du < .012) & inside
            lash = (du >= .012) & (du < .02) & inside
            r_, g_, b_ = np.where(rim, 175, r_), np.where(rim, 30, g_), np.where(rim, 32, b_)
            r_, g_, b_ = np.where(lash, 60, r_), np.where(lash, 12, g_), np.where(lash, 14, b_)
            Rb[up], Gb[up], Bb[up] = r_, g_, b_
        lo = lid & (Yb >= botb)
        if lo.any():
            x, y, bt = Xb[lo], Yb[lo], botb[lo]
            dl = y - bt
            q = q_(x)
            inside = np.abs(x) < 1
            ect = .035 * q ** .8 + .006
            bpi = bpb[lo]
            wl = (dl < .02) & inside
            raw = (dl >= .02) & (dl < .02 + ect) & inside
            lashl = (dl >= .02 + ect) & (dl < .03 + ect) & inside
            r_, g_, b_ = Rb[lo], Gb[lo], Bb[lo]
            r_ = np.where(wl, mix(200, 150, bpi), r_)
            g_ = np.where(wl, mix(60, 8, bpi), g_)
            b_ = np.where(wl, mix(60, 12, bpi), b_)
            hl = wl & (dl < .006)
            r_, g_, b_ = np.where(hl, mix(r_, 250, .5), r_), np.where(hl, mix(g_, 200, .5), g_), np.where(hl, mix(b_, 195, .5), b_)
            rw = sm(0, ect, dl - .02)
            nr = self.nn[self.c0:self.c1, self.r0:self.r1][lo]
            r_ = np.where(raw, (175 + 45 * nr) * (1 - .45 * rw), r_)
            g_ = np.where(raw, (26 + 20 * nr) * (1 - .45 * rw), g_)
            b_ = np.where(raw, (32 + 16 * nr) * (1 - .45 * rw), b_)
            r_, g_, b_ = np.where(lashl, 70, r_), np.where(lashl, 14, g_), np.where(lashl, 16, b_)
            far = (~wl) & (~raw) & (~lashl)
            ff = 1 + .09 * np.exp(-((dl - .1) / .03) ** 2)
            Rb[lo], Gb[lo], Bb[lo] = np.where(far, r_ * ff, r_), np.where(far, g_ * ff, g_), np.where(far, b_ * ff, b_)


        stp = min(self.cellx, self.celly) * .5
        for arr, upper in ((self.lash_up, True), (self.lash_lo, False)):
            if not len(arr):
                continue
            x0, ln, s, kc = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            q = q_(x0)
            if upper:
                base = mix(lid_closed(x0), up_full(x0) + gy * .35 * q - .03 * self.agit * q, min(op, 1))
            else:
                base = mix(lid_closed(x0), lo_full(x0) + gy * .18 * q, .3 + .7 * min(op, 1)) + .03 + .035 * q ** .8 + .006
            K = max(2, int(math.ceil(ln.max() / stp)))
            fr = (np.arange(1, K + 1) / K)[None, :]
            du = ln[:, None] * fr
            xx = x0[:, None] + s[:, None] * du + kc[:, None] * du * du
            yy = base[:, None] - du if upper else base[:, None] + du
            slope = s[:, None] + 2 * kc[:, None] * du
            gl = slope_glyph(slope if upper else -slope, self.aspect)
            col = (82, 10, 12) if upper else (70, 12, 12)
            self.mark(xx.ravel(), yy.ravel(), R, G, B, OV, gl.ravel(), col, .95)


        for d in self.drips:
            if d['wait'] > 0:
                continue
            fade = max(0.0, 1 - d['age'] / 10) if d['st'] == 2 else 1.0
            ty0 = d['y0'] + .02
            if d['st'] > 0 and d['yh'] > ty0:
                ys = np.arange(ty0, d['yh'], self.celly * .5)
                if len(ys):
                    sfr = (ys - ty0) / max(.001, d['yh'] - ty0)
                    rel = ys - d['y0']
                    xx = d['x0'] + d['amp'] * np.sin(rel * 9 + d['ph']) + .005 * np.sin(rel * 31 + d['ph'] * 2)
                    sl = np.gradient(xx, ys) if len(ys) > 1 else np.zeros(1)
                    gl = np.where(sfr > .15, -1, slope_glyph(-sl, self.aspect))
                    a = fade * (.8 + .2 * sfr)
                    for off, k in ((0.0, 1.0), (.9, .6)):
                        if off and d['r'] <= .01:
                            continue
                        c = np.floor((self.cx + (xx + off * self.cellx) * self.W) / self.cw).astype(int)
                        r = np.floor((self.cy + ys * self.W) / self.ch).astype(int)
                        ok = (c >= 0) & (r >= 0) & (c < self.cols) & (r < self.rows)
                        c, r, aa, ss, g = c[ok], r[ok], a[ok] * k, sfr[ok], gl[ok]
                        R[c, r] = mix(R[c, r], mix(150, 236, ss) * (1 if k == 1 else .6), aa)
                        G[c, r] = mix(G[c, r], mix(4, 16, ss), aa)
                        B[c, r] = mix(B[c, r], mix(8, 22, ss), aa)
                        if k == 1:
                            OV[c, r] = np.where((g >= 0) & (aa > .5), g, -1)
                            self.stain[c, r] = np.maximum(self.stain[c, r], .5)
            hy = d['y0'] + d['r'] * .9 if d['st'] == 0 else d['yh']
            hx = self.drip_x(d, hy)
            rx, ry = d['r'], d['r'] * 1.35
            if rx <= 0:
                continue
            ca = max(0, int((self.cx + (hx - rx) * self.W) // self.cw))
            cb = min(self.cols - 1, int((self.cx + (hx + rx) * self.W) // self.cw))
            ra = max(0, int((self.cy + (hy - ry) * self.W) // self.ch))
            rb = min(self.rows - 1, int((self.cy + (hy + ry) * self.W) // self.ch))
            if ca > cb or ra > rb:
                continue
            u = (self.xs[ca:cb + 1, None] - hx) / rx
            vv = (self.ys[None, ra:rb + 1] - hy) / ry
            qq = u * u + vv * vv
            a = sm(1.3, .7, qq) * fade
            bb = np.sqrt(np.clip(1 - qq, 0, 1))
            shd = .55 + .45 * bb * (.7 - .5 * u - .5 * vv)
            hr, hg, hb = 210 * shd, 14 * shd, 20 * shd
            hi = (u < -.15) & (u > -.75) & (vv < -.15) & (vv > -.75)
            hr, hg, hb = np.where(hi, 255, hr), np.where(hi, 190, hg), np.where(hi, 190, hb)
            sl_ = (slice(ca, cb + 1), slice(ra, rb + 1))
            R[sl_], G[sl_], B[sl_] = mix(R[sl_], hr, a), mix(G[sl_], hg, a), mix(B[sl_], hb, a)
            OV[sl_] = np.where(a > .5, -1, OV[sl_])


        mxc = np.maximum(np.maximum(R, G), B)
        L = .55 * (.299 * R + .587 * G + .114 * B) / 255 + .45 * mxc / 255
        gi = self.lut[np.clip((L + self.dither) * 255, 0, 255).astype(np.int32)]
        gi = np.where(OV >= 0, OV, gi)
        k = np.where(mxc > 1, (125 + 130 * np.clip(L * 1.5, 0, 1)) / np.maximum(mxc, 1), 0)
        disp = np.clip(np.stack([R * k, G * k, B * k], -1), 0, 255).astype(np.uint8)
        gray = self.atlas[gi].transpose(0, 2, 1, 3).reshape(self.pw, self.ph)
        pg.surfarray.blit_array(self.gray, gray)
        screen.blit(self.gray, (0, 0))
        pg.surfarray.blit_array(self.small, disp)
        screen.blit(pg.transform.scale(self.small, (self.pw, self.ph)), (0, 0), special_flags=pg.BLEND_MULT)
        if self.glow:
            raw = np.clip(np.stack([R, G, B], -1) * .26, 0, 255).astype(np.uint8)
            pg.surfarray.blit_array(self.small_glow, raw)
            screen.blit(pg.transform.smoothscale(self.small_glow, (self.pw, self.ph)), (0, 0), special_flags=pg.BLEND_ADD)


def draw_reticle(screen, pos, pulse, provoke):
    x, y = pos
    r = int(11 + 3 * (pulse - 1) + 8 * provoke)
    for col, wd, extra in (((0, 0, 0), 5, 1), ((255, 60, 48), 2, 0)):
        pg.draw.circle(screen, col, (x, y), r + extra, wd)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a = (x + dx * (r - 4), y + dy * (r - 4))
            b = (x + dx * (r + 7), y + dy * (r + 7))
            pg.draw.line(screen, col, a, b, wd + 1 if extra else wd)
    pg.draw.circle(screen, (0, 0, 0), (x, y), 3)
    pg.draw.circle(screen, (255, 235, 230), (x, y), 2)


def main():
    ap = argparse.ArgumentParser(description="A gory, psychotic ASCII eye that stares at your cursor.")
    ap.add_argument("--detail", type=int, choices=(1, 2, 3), default=2, help="1 coarse, 2 fine, 3 finest")
    ap.add_argument("--size", default="1280x800", help="window size, e.g. 1280x800")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--no-glow", action="store_true")
    ap.add_argument("--shot", help=argparse.SUPPRESS)
    ap.add_argument("--look", default="0.75,0.3", help=argparse.SUPPRESS)
    ap.add_argument("--seconds", type=float, default=6, help=argparse.SUPPRESS)
    a = ap.parse_args()

    pg.init()
    pg.display.set_caption("psycho eye")
    w, h = (int(v) for v in a.size.lower().split("x"))
    flags = pg.RESIZABLE | (pg.FULLSCREEN if a.fullscreen else 0)
    screen = pg.display.set_mode((0, 0) if a.fullscreen else (w, h), flags)
    pg.mouse.set_visible(False)
    eye = Eye(screen.get_size(), a.detail, not a.no_glow)
    hud_font = pg.font.Font(pg.font.match_font("dejavusansmono") or None, 14)
    help_on, help_until = True, time.time() + 8
    clock = pg.time.Clock()
    fs = a.fullscreen

    if a.shot:
        lx, ly = (float(v) for v in a.look.split(","))
        mpos = (int(lx * screen.get_width()), int(ly * screen.get_height()))
        steps = int(a.seconds * 30)
        for i in range(steps):
            eye.update(1 / 30, mpos, True)
        eye.render(screen)
        draw_reticle(screen, mpos, eye.pulse, eye.provoke)
        pg.image.save(screen, a.shot)
        return

    while True:
        dt = min(.05, clock.tick(60) / 1000)
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                return
            if ev.type == pg.VIDEORESIZE and not fs:
                screen = pg.display.set_mode(ev.size, pg.RESIZABLE)
                eye.resize(screen.get_size())
            if ev.type == pg.MOUSEBUTTONDOWN:
                eye.provoke_now()
            if ev.type == pg.KEYDOWN:
                if ev.key in (pg.K_ESCAPE, pg.K_q):
                    return
                if ev.key in (pg.K_1, pg.K_2, pg.K_3):
                    eye.detail = {pg.K_1: 1, pg.K_2: 2, pg.K_3: 3}[ev.key]
                    eye.resize(screen.get_size())
                if ev.key == pg.K_g:
                    eye.glow = not eye.glow
                if ev.key == pg.K_h:
                    help_on = not help_on
                    help_until = time.time() + 1e9
                if ev.key == pg.K_f:
                    fs = not fs
                    screen = pg.display.set_mode((0, 0) if fs else (w, h), (pg.FULLSCREEN if fs else 0) | pg.RESIZABLE)
                    eye.resize(screen.get_size())
                if ev.key == pg.K_p:
                    name = os.path.join(os.path.dirname(os.path.abspath(__file__)), time.strftime("psycho-eye-%Y%m%d-%H%M%S.png"))
                    pg.image.save(screen, name)
        focused = pg.mouse.get_focused()
        mpos = pg.mouse.get_pos()
        eye.update(dt, mpos, focused)
        screen.fill((0, 0, 0))
        eye.render(screen)
        if focused:
            draw_reticle(screen, mpos, eye.pulse, eye.provoke)
        if help_on and time.time() < help_until:
            txt = "move: it stares   click: provoke   1/2/3: detail   G: glow   F: fullscreen   P: screenshot   H: help   Esc: quit"
            s = hud_font.render(txt, True, (190, 90, 80))
            screen.blit(s, (14, screen.get_height() - s.get_height() - 12))
        pg.display.flip()


if __name__ == "__main__":
    main()
