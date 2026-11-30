# Ply

Walk a building once with a phone; get a photoreal, walkable, searchable 3D twin with indoor navigation.
Team Ply · Techfest 2026-27 "Namma Space".

| Folder | What |
|---|---|
| `app/` | The website (Vite + React + three.js + Spark): landing film, in-browser capture app, WASD walkthrough, capture guide. Deployed to https://ricco.codes/ply/ by `.github/workflows/pages.yml`. |
| `cloud/` | Ply API: one Cloudflare Worker (R2 uploads, D1 job queue, results for the viewer). |
| `pipeline/` | `plypipe`: video → frames → COLMAP → floor/scale → occupancy → gsplat → SPZ, plus the GPU worker (`python -m plypipe.worker`) and Kaggle/RunPod setups. |
| `docs/` | Capture SOP (also rendered at /ply/guide.html) and [PROCESSING.md](docs/PROCESSING.md): how a run picks its own frame rate, resolution and gaussian budget. |

## Setup

Requirements: Python 3.12, ffmpeg, Node 20; a CUDA GPU (torch + gsplat) for the training stage.
Dependencies are pinned in `pipeline/pyproject.toml` (pipeline) and `app/package.json` (web app).

```bash
# pipeline: frames, camera solve, floor and scale, occupancy (CPU is enough for these stages)
cd pipeline
python3 -m venv .venv && .venv/bin/pip install -e '.[test]' 'pycolmap==4.2.1'
.venv/bin/python -m plypipe run /path/to/folder-of-clips --out work/test --until occupancy --features sift --device cpu
# full run with training on a CUDA machine (GPU wheels: pipeline/README.md, "Pinned stack")
.venv/bin/python -m plypipe run /path/to/folder-of-clips --out work/my-room --preset standard

# web app (the walkthrough viewer)
cd ../app
npm ci && npm run dev        # then open /walk.html?scene=<url of a scene.json>
```

Sample data is in [`test/`](test/README.md) (frames from the classroom capture and `run.sh`). Kaggle, Modal, AI Kosh
and Windows worker setups are in [`pipeline/README.md`](pipeline/README.md). No API keys are in this repository: the
workers read their own `config.json`, which is never committed.

## Round 2 submission

`docs/round2/` holds the abstract (`Abstract_TM-18D1E070E23.pdf`), the capture SOP, the cost analysis and the video
script; `submission/round2/` holds `links.txt` and the raw-capture log. The twins: [classroom block](https://ricco.codes/ply/walk.html?scene=https%3A%2F%2Fply-api.ricco-ply.workers.dev%2Fv1%2Fscenes%2F6efa6bd0-2c3f-4370-8652-b22966cdcffc%2Fscene.json).

## Licence and ownership

Ply is proprietary and confidential. Copyright (c) 2026 Ricco Marcelino. All rights reserved.
No use, copying, distribution or commercial exploitation is permitted without a written
agreement — see [LICENSE](LICENSE). Contributions are accepted only under the
[Contributor Licence Agreement](CLA.md) (see [CONTRIBUTING.md](CONTRIBUTING.md)).

Third-party components keep their own licences; they are listed with their terms in
[NOTICE](NOTICE). The vendored editor (SuperSplat) and the isometric figure kit are MIT and
their licence texts ship beside them.
