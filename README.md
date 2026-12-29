# 3D Part Representation Learning — Research Dashboard

GitHub Pages research log and decomposable architecture explorer tracking ongoing extensions beyond [ALIGN-Parts (CVPR Findings 2026)](https://name-that-part.github.io/).

## Live Site

- `https://part-representation-learning.github.io/project-dashboard/`

## Structure

- `index.html` — Static single-page tabbed interface (Architecture, Results, Preferred Setup, Roadmap, Paper Website, Research Log)
- `static/css/dashboard.css` — Pure-white academic stylesheet
- `static/js/dashboard.js` — Interactive architecture diff explorer, Blender comparison gallery, SVG Pareto chart, and booktabs tables
- `static/data/ablation_results.json` — Verified metrics, latency stats, 24-category breakdown, and 10K/100K parameter budgets
- `static/data/gallery_manifest.json` — Object metadata and GT-aligned part legends
- `assets/renders/` — Headless Blender 4.0 Cycles renders (6 PartNet 10K objects × GT + completed variants)
- `assets/paper/` — Reference figures from ALIGN-Parts (`arXiv:2512.18003`)
- `scripts/build_data.py` — Regenerates `static/data/ablation_results.json` from verified evaluation receipts

## Local Preview

```bash
python3 -m http.server 8000
```

Then open `http://localhost:8000` in a browser.

## Updating Results

After downloading new `compute_miou.py` JSON receipts and `latency_6000ada.json` into `../.tmp/dashboard_receipts/`:

```bash
python3 scripts/build_data.py
```
