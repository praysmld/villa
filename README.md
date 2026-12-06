# Evidence for ScrollPrize/villa#2840

These are the fits behind the numbers in [#2840](https://github.com/ScrollPrize/villa/pull/2840), so anyone can rescore them.
They come in three release assets (`https://github.com/praysmld/villa/releases/tag/pr2840-evidence`):

| asset | size | sha256 |
|---|---|---|
| `pr2840_paris4_default_start16.ckpt` | 977 MB | `7e5ae3953d87ffd511cde867ff493994ad7224a81433216d972fe9727529efee` |
| `pr2840_paris4_this_pr_start16.ckpt` | 977 MB | `d8ac14bd3ea5bc860fcf4f6bba89b11d001ff4994f3f7f5154304b12e9cd3a9b` |
| `pr2840_evidence_fit_grids.tar` | 573 MB | listed on the release page |

## What each fit is

All fits are tracks + Lasagna normals + grad_mag, with no rays, run for 30,000 steps. Each folder has the exact config
overrides (`overrides.json`), the fit log, the end-of-fit track evaluation (`satisfaction_metrics_fitted.json`) and the
fitted windings as tifxyz (`fit_grid/`, one folder per winding).

| folder | PR row | windings per turn | within half a winding | spread | satisfied track points |
|---|---|---|---|---|---|
| `paris4/default_start16` | Paris 4, default | 1.32 | 50 % | 2.31 | 61.3 % |
| `paris4/pr2840_start16` | Paris 4, this PR | 0.98 | 93 % | 0.87 | 62.9 % |
| `paris4/default_start21.5` | Paris 4, hand-tuned start 21.5 | 1.03 | 94 % | 0.83 | 54.5 % |
| `pherc0343/default_start16` | PHerc. 343, default | 1.29 | 46 % | 3.17 | 59.6 % |
| `pherc0343/pr2840_start16` | PHerc. 343, this PR | 0.97 | 69 % | 1.84 | 60.0 % |
| `pherc0211/old_settings_start20` | PHerc. 0211, old settings | see below | | | |
| `pherc0211/pr2840_start20` | PHerc. 0211, this PR | see below | | | |

The two Paris 4 checkpoints are `paris4/default_start16` and `paris4/pr2840_start16`. The default fit here is the
Dec 2 rerun of the November default fit (November: 1.33 / 49 %); it is the one the slips table in the PR used.

- Paris 4 is scored on the curated band `PHercParis4/verified_patches/0000_mid_band_final` (z 9,900 to 10,900), in
  `band.txt`. PHerc. 343 is scored on Nieuwlaar's `concat_w047-w048_R5B2_z9500-11000.tifxyz`, in `mw.json`. The
  score is the fit's winding coordinate read at every mesh node; windings per turn is the slope of that coordinate
  against the angle along the mesh, after taking out the mesh's own turns.
- Slips per wrap: `paris4/*/default16.json`, `pr_s1.json` and `start21.5.json` are the
  [jo-tud/spiralfiteval](https://github.com/jo-tud/spiralfiteval) outputs. To rescore:
  `spiralfiteval score <folder>/fit_grid --references PHercParis4 --z 9900 10900 --floors 3 --ladders data/spiral_datasets/PHercParis4/abs_winding.json data/spiral_datasets/PHercParis4/relative_windings.json`

## Code the fits ran on

The fits ran on the First Letters campaign's checkout of villa (5a4388f, Oct 3) with the PR's change behind config flags.
The default fits used that checkout as is; the PR fits used it plus the experiment branch commit
[ea4be98](https://github.com/praysmld/villa/commit/ea4be98) (branch
[`exp-spacing-trains-dr`](https://github.com/praysmld/villa/compare/5a4388f...exp-spacing-trains-dr), six commits on 5a4388f). In the
`overrides.json` of a PR fit, `"dense_spacing_normal_gradient": true` is the experiment branch's name for what the PR
calls `dense_spacing_project_on_normal` (the PR folds the two into one setting). `iter_lasagna_losses` on that checkout
is byte-identical to main 17502fd apart from this change.

Both Paris 4 checkpoints load into `SpiralAndTransform` from the PR branch with `load_state_dict` in strict mode (built
as in `flatten_spiral_checkpoint._build_model`, umbilicus `PHercParis4/umbilicus.json`). Fitted dr_per_winding is
15.68 for the default fit and 16.18 for this PR's fit. The checkpoints keep the optimiser state, so a zero-step resume works.

## PHerc. 0211: the letter band

Band z 7,600 to 9,100, start 20, 135 windings, tracks only. The letter sheet is Priyank Aranke's published v9 mesh
(`PHerc0211-crop1711-lines123-manual-20261028-1316-legacyuv20-v9_mesh`). `near.jsonl` gives, for each fitted winding,
the share of the letter mesh's nodes within 6 voxels of it:

- old settings: 4 windings (w031 47 %, w030 38 %, w032 23 %, w033 7 %)
- this PR (factor 0.1842 from `calibrate_grad_mag.py`, weight 360): 3 windings (w029 41 %, w028 33 %, w030 8 %)

`letter_winding_snapped_to_m7/` holds the main letter winding of each fit after snapping it to the m7 surface
prediction (old w031, this PR w029). `renders/` has the render + Studio output for each: the CT surface layer
(`*_ct.npy`) and the ink map for face=out (`*_out.npy`), same box margins and settings for both.

Figures:

- `pherc0211_paired_render.jpg`: the two snapped letter windings, aligned by the peak normalized cross-correlation of
  their ink maps (0.685 at horizontal scale 0.925; chance with one map flipped is 0.27 to 0.32), stacked as old CT,
  PR CT, old ink, PR ink. The letter rows sit in the same places. In the lower left third the PR's surface bends (the
  curved fold in its CT panel) and its ink is fainter there.
- `pherc0211_xsection_z8400.png` (and `_z7900`, `_z8900`): one CT slice through the letter region with the letter mesh
  (cyan, dashed), each fit's letter winding (red) and its two neighbours (yellow). Median gap from the letter winding to
  its neighbours: old 10 to 13 voxels, this PR 17 to 21 voxels, at all three slices. Median distance from the letter
  winding to the letter mesh: old 6.1 / 8.9 / 6.5 voxels, this PR 7.7 / 8.4 / 7.5 (z 8,400 / 7,900 / 8,900). So the
  PR's neighbouring windings sit almost twice as far apart as the old fit's, and its letter winding is no closer to
  the letter sheet; along the lower limb at z 8,400 it runs below it.

`paired_render.py`, `xsection.py` and `ink_match.py` made these numbers and figures; local paths in them are shortened
to `~`. The CT slice comes from level 1 of the public volume
`PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr`.
