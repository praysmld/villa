# How much of the old fit's Studio ink a refit reproduces: peak normalized cross-correlation of the two ink maps
# (4x downsampled, horizontal scale 0.85-1.15, any shift), against the same with the refit flipped (chance level).
import sys, numpy as np
def load(p, f=4):
    a = np.load(p).astype(np.float32); h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
def ncc_peak(ref, mov):
    H, W = ref.shape[0] + mov.shape[0], ref.shape[1] + mov.shape[1]
    r = (ref - ref.mean()) / ref.std(); m = (mov - mov.mean()) / mov.std()
    c = np.fft.irfft2(np.fft.rfft2(r, (H, W)) * np.conj(np.fft.rfft2(m, (H, W))), (H, W))
    ov = np.fft.irfft2(np.fft.rfft2(np.ones_like(r), (H, W)) * np.conj(np.fft.rfft2(np.ones_like(m), (H, W))), (H, W))
    ok = ov > 0.5 * min(r.size, m.size)  # need at least half overlap
    return float((c[ok] / ov[ok]).max())
def rescale(a, s):
    x = np.linspace(0, a.shape[1] - 1, int(a.shape[1] * s))
    i = np.clip(x.astype(int), 0, a.shape[1] - 2); t = x - i
    return a[:, i] * (1 - t) + a[:, i + 1] * t
ref = load(sys.argv[1])
for p in sys.argv[2:]:
    m = load(p); s = [ncc_peak(ref, rescale(m, k)) for k in np.linspace(0.85, 1.15, 7)]
    c = [ncc_peak(ref, rescale(m[::-1, ::-1], k)) for k in np.linspace(0.85, 1.15, 7)]
    print(f"{p.split('/')[-1][:-15]:<22} match {max(s):.3f}  flipped (chance) {max(c):.3f}")
