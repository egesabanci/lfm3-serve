"""Draws docs/assets/banner.png. The sea is made of 1024 x 256 = 262,144 dots, one for every token of context.

Run: .venv-mlx/bin/python docs/assets/src/banner.py   (needs Pillow and the JetBrains Mono font)
"""
import pathlib, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = pathlib.Path(__file__).resolve().parents[1] / "banner.png"
FONTS = pathlib.Path.home() / "Library/Fonts"; font = lambda w, s: ImageFont.truetype(str(FONTS / f"JetBrainsMonoNerdFont-{w}.ttf"), s)
W, H, P, B = 3072, 1152, 3, 4                                   # one dot every 3 px, 4 x 4 dots share a color
COLS, ROWS = 1024, 256; assert COLS * ROWS == 262144
INK = (19, 17, 31)
VIOLET = [(34, 30, 58), (54, 46, 98), (84, 72, 158), (112, 98, 206), (139, 124, 246), (186, 176, 255), (238, 235, 255)]
TEAL = [(20, 40, 50), (20, 66, 72), (25, 108, 104), (33, 146, 134), (43, 184, 163), (122, 220, 203), (226, 250, 244)]

def noise(x, y, seed):                                          # smooth value noise
    g = np.random.default_rng(seed).random((64, 64)); i, j = np.floor(x).astype(int), np.floor(y).astype(int); f, h = x - i, y - j; f, h = f * f * (3 - 2 * f), h * h * (3 - 2 * h); a = lambda m, n: g[(i + m) % 64, (j + n) % 64]
    return (a(0, 0) * (1 - f) + a(1, 0) * f) * (1 - h) + (a(0, 1) * (1 - f) + a(1, 1) * f) * h
def fbm(x, y, s, n=3): return sum(noise(x * 2 ** k, y * 2 ** k, s + k) / 2 ** k for k in range(n)) / (2 - 2 ** (1 - n))

bw, bh = COLS // B, ROWS // B; x, y = np.meshgrid(np.arange(bw), np.arange(bh)); u, v = x / 62, y / 30
warp = fbm(u + 3, v + 7, 11, 2); flow = v * 1.15 + .34 * np.sin(u * 2.1 + 3.2 * warp) + 1.5 * fbm(u * .9 + 1.4 * warp, v * .55, 23, 2) - u * .10
band = flow * 3.1; index, edge = np.floor(band).astype(int), band % 1       # ribbons, bright at the upper edge and dark below it
bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 - .47
shine = fbm(u * 1.7, v * .8 + 4, 37, 2); light = (1 - edge) ** 1.25 * (.62 + .62 * shine) + .07 + .10 * (x / bw)
level = np.clip(np.round(light * 6.1 + bayer[y % 4, x % 4] * .9), 0, 6).astype(int)
chip = (index * 5) % 3 == 1                                      # two chips take turns, so the ribbons have two colors
colors = np.where(chip[..., None], np.array(TEAL)[level], np.array(VIOLET)[level]).astype(np.uint8)

im = np.empty((H, W, 3), np.uint8); im[:] = INK; top = H - ROWS * P; dots = 0
cells = colors.repeat(B, 0).repeat(B, 1)
for r in range(ROWS):                                           # every dot is 2 x 2 bright pixels, the rest of its 3 x 3 square is a darker shade
    c = cells[r].astype(np.float32); dark = (c * .62 + np.array(INK) * .10).astype(np.uint8); row = np.stack([cells[r], cells[r], dark], 1).reshape(W, 3)
    im[top + r * P:top + r * P + 2] = row; im[top + r * P + 2] = np.repeat(dark, 3, 0); dots += cells.shape[1]
assert dots == 262144
img = Image.fromarray(im); d = ImageDraw.Draw(img)
d.text((108, 44), "lfm3-serve", font=font("ExtraBold", 184), fill=(246, 244, 255))
d.text((116, 268), "262,144 tokens of context on a 16 GB MacBook", font=font("Regular", 56), fill=(190, 184, 224))
t = "each dot is one token"; f = font("Regular", 36); d.text((W - 112 - d.textlength(t, font=f), 290), t, font=f, fill=(132, 126, 168))
img.save(OUT, optimize=True); print(OUT, img.size, dots, "dots", round(OUT.stat().st_size / 1e3), "KB")
