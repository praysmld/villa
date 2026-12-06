# Cross-section for PR #2840: one CT slice of PHerc. 0211 (level 1 of the public volume, 2x downsampled) through the
# letter region, with the letter winding of the old fit and of this PR's fit (and their neighbours) where they cut it, and
# Priyank Aranke's v9 letter mesh (the sheet that carries the letters) as a dashed line.
#   python xsection.py <z (level-0 voxels)> <out.png> <chunk cache dir>
import sys, os, glob, urllib.request, numpy as np, tifffile
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
z0, out, cache = int(sys.argv[1]), sys.argv[2], sys.argv[3]
E = "~/project/vesuvius/exp/e2e211/"
V9 = sys.argv[4] if len(sys.argv) > 4 else "~/Documents/postel/first_letters/ref211/v9/mesh/normalized-tifxyz/"  # LZW tifs need imagecodecs; pass an uncompressed copy
URL = open("~/Documents/postel/first_letters/data/PHerc0211/VOLUME_URL").read().strip()[:-2] + "/1"
C = 128; L = 2  # chunk edge, level-1 downsampling

def cut(d):
    """(x, y) where a tifxyz mesh crosses z = z0, one point per grid column (linear along the rows)."""
    x, y, z = (tifffile.imread(f"{d}/{a}.tif").astype(np.float64) for a in "xyz")
    z[(z <= 0) | ~np.isfinite(z)] = np.nan
    pts = []
    for j in range(z.shape[1]):
        c = z[:, j] - z0; s = np.where(np.isfinite(c[:-1]) & np.isfinite(c[1:]) & (np.sign(c[:-1]) != np.sign(c[1:])))[0]
        for i in s[:1]:
            t = c[i] / (c[i] - c[i + 1]); pts.append((x[i, j] + t * (x[i + 1, j] - x[i, j]), y[i, j] + t * (y[i + 1, j] - y[i, j])))
    return np.array(pts).reshape(-1, 2)

def chunk(cz, cy, cx):
    p = f"{cache}/{cz}_{cy}_{cx}.raw"
    if not os.path.exists(p):
        with urllib.request.urlopen(f"{URL}/{cz}/{cy}/{cx}", timeout=60) as r: open(p, "wb").write(r.read())
    a = np.frombuffer(open(p, "rb").read(), np.uint8)
    return a.reshape(C, C, C) if a.size == C ** 3 else np.zeros((C, C, C), np.uint8)

ref = cut(V9)
x0, y0 = (ref.min(0) - 160).astype(int) // L; x1, y1 = (ref.max(0) + 160).astype(int) // L
zl = z0 // L
os.makedirs(cache, exist_ok=True)
img = np.zeros((y1 - y0, x1 - x0), np.uint8)
for cy in range(y0 // C, (y1 - 1) // C + 1):
    for cx in range(x0 // C, (x1 - 1) // C + 1):
        a = chunk(zl // C, cy, cx)[zl % C]
        ys, xs = slice(max(y0, cy * C), min(y1, cy * C + C)), slice(max(x0, cx * C), min(x1, cx * C + C))
        img[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = a[ys.start - cy * C:ys.stop - cy * C, xs.start - cx * C:xs.stop - cx * C]

fits = [("old settings (default spacing loss)", "old", "w031"), ("this PR", "NGw360", "w029")]
fig, axes = plt.subplots(1, 2, figsize=(2 * img.shape[1] / 100, img.shape[0] / 100 + 0.6), dpi=100)
ext = (x0 * L, x1 * L, y1 * L, y0 * L)
for ax, (title, tag, main) in zip(axes, fits):
    ax.imshow(img, cmap="gray", extent=ext, vmin=np.percentile(img[img > 0], 1), vmax=np.percentile(img[img > 0], 99.5))
    k = int(main[1:]); cuts = {}
    for w in (f"w{k - 1:03d}", f"w{k + 1:03d}", main):  # the letter winding and its two neighbours
        p = cuts[w] = cut(f"{E}{tag}/meshes/meshes/fitted/{w}")
        gap = np.r_[0, np.where(np.hypot(*np.diff(p, axis=0).T) > 40)[0] + 1, len(p)]  # don't join across holes
        for a, b in zip(gap[:-1], gap[1:]):
            ax.plot(p[a:b, 0], p[a:b, 1], "-", lw=2.0 if w == main else 1.2, color="#ff3b30" if w == main else "#ffcc00")
    ax.plot(ref[:, 0], ref[:, 1], "--", lw=1.6, color="#30d0ff")
    near = lambda a, b: np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1)  # each point of a to b
    m = cuts[main]; gaps = [np.median(near(m, cuts[w])) for w in cuts if w != main]; off = near(m, ref)
    print(f"{tag} {main}: median gap to neighbours {gaps[0]:.1f} / {gaps[1]:.1f} vox; distance to v9 mesh "
          f"median {np.median(off):.1f}, p90 {np.percentile(off, 90):.1f}, share within 6 vox {np.mean(off <= 6):.0%}")
    ax.set_title(f"{title}: red = letter winding {main}, yellow = its neighbours", fontsize=10)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle(f"PHerc. 0211, CT slice z = {z0} (9.362 um voxels, shown at 2x downsampling). Cyan dashed: Priyank Aranke's "
             "v9 letter mesh.", fontsize=10)
fig.tight_layout(); fig.savefig(out); print("wrote", out, img.shape, "crop x", x0 * L, x1 * L, "y", y0 * L, y1 * L)
