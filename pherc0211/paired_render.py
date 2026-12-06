# Paired before/after figure for PR #2840: the old fit's and this PR's main letter winding on PHerc. 0211 (both
# snapped to m7, same render + Studio settings), aligned by the peak NCC of their ink maps (as ink_match.py), stacked:
# old CT layer, PR CT layer, old ink (face=out), PR ink.   python paired_render.py <out.jpg>
import sys, numpy as np
from PIL import Image, ImageDraw
R = "~/project/vesuvius/exp/e2e211/render/"
OLD, NEW = "old_w031_snapped", "NGw360_w029_snapped"
F = 4  # search on 4x downsampled maps; draw at 2x

def down(a, f):
    a = a.astype(np.float32); h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))

def ncc_map(ref, mov):
    H, W = ref.shape[0] + mov.shape[0], ref.shape[1] + mov.shape[1]
    r = (ref - ref.mean()) / ref.std(); m = (mov - mov.mean()) / mov.std()
    c = np.fft.irfft2(np.fft.rfft2(r, (H, W)) * np.conj(np.fft.rfft2(m, (H, W))), (H, W))
    ov = np.fft.irfft2(np.fft.rfft2(np.ones_like(r), (H, W)) * np.conj(np.fft.rfft2(np.ones_like(m), (H, W))), (H, W))
    s = np.where(ov > 0.5 * min(r.size, m.size), c / np.maximum(ov, 1), -1)
    i = np.unravel_index(np.argmax(s), s.shape)
    return s[i], i  # i = shift (mod H, W) of mov relative to ref

def rescale_cols(a, s):
    x = np.linspace(0, a.shape[1] - 1, int(round(a.shape[1] * s)))
    i = np.clip(x.astype(int), 0, a.shape[1] - 2); t = x - i
    return a[:, i] * (1 - t) + a[:, i + 1] * t

ink = {k: np.load(R + k + "_out.npy").astype(np.float32) for k in (OLD, NEW)}
ct = {k: np.load(R + k + "_ct.npy").astype(np.float32) for k in (OLD, NEW)}
ref = down(ink[OLD], F)
best = max((ncc_map(ref, rescale_cols(down(ink[NEW], F), s)) + (s,) for s in np.linspace(0.85, 1.15, 13)),
           key=lambda t: t[0])
score, (dy, dx), s = best
H, W = ref.shape[0] + down(ink[NEW], F).shape[0], ref.shape[1] + int(round(down(ink[NEW], F).shape[1] * s))
dy = dy - H if dy > H // 2 else dy; dx = dx - W if dx > W // 2 else dx
print(f"peak NCC {score:.3f} at x-scale {s:.3f}, shift rows {dy * F}, cols {dx * F} (full-res pixels)")

# Put the PR maps on the old map's grid (2x downsampled), keep the overlap.
G = 2
def on_old_grid(a):
    a = rescale_cols(down(a, G), s); out = np.full(down(ink[OLD], G).shape, np.nan, np.float32)
    oy, ox = dy * F // G, dx * F // G
    ys, xs = slice(max(0, oy), min(out.shape[0], oy + a.shape[0])), slice(max(0, ox), min(out.shape[1], ox + a.shape[1]))
    out[ys, xs] = a[ys.start - oy:ys.stop - oy, xs.start - ox:xs.stop - ox]
    return out
panels = [("before (old settings, winding w031)  CT surface layer", down(ct[OLD], G)),
          ("after (this PR, winding w029)  CT surface layer", on_old_grid(ct[NEW])),
          ("before  Studio ink, face=out", down(ink[OLD], G)),
          ("after  Studio ink, face=out", on_old_grid(ink[NEW]))]
both = np.isfinite(panels[1][1]) & (panels[0][1] > 0) & (panels[1][1] > 0)
rows, cols = np.where(both.any(1))[0], np.where(both.any(0))[0]
crop = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))

def to_u8(a, lo, hi):
    return (np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
tiles = []
for title, a in panels:
    a = a[crop]; ctl = "CT" in title
    img = Image.fromarray(to_u8(a, *( (40, 180) if ctl else (0.0, 0.9) )))
    lab = Image.new("L", (img.width, 22), 30); ImageDraw.Draw(lab).text((6, 5), title, fill=230)
    tiles += [lab, img]
fig = Image.new("L", (max(t.width for t in tiles), sum(t.height for t in tiles)))
y = 0
for t in tiles: fig.paste(t, (0, y)); y += t.height
fig.save(sys.argv[1], quality=90)
print("wrote", sys.argv[1], fig.size)
