# Ply

Walk a building once with a phone or an action camera, and get a photoreal 3D twin you can walk through, search and
navigate, in the browser or in AR.
Team Ply · Techfest 2026-27 "Namma Space".

| Folder | What |
|---|---|
| `app/` | The website (Vite + React + three.js + Spark): landing film, in-browser capture app, the walkthrough (WASD, several floors, places and search, measuring, routes, AR navigation on Android Chrome) and the capture guide. Deployed to https://ricco.codes/ply/ by `.github/workflows/pages.yml`. |
| `cloud/` | Ply API: one Cloudflare Worker. D1 holds the job queue; captures and results sit in an S3-compatible bucket (Backblaze B2). It wakes the GPU worker on Modal when a job is queued, and serves jobs to the worker PCs the team assigns them to. Deployed by `.github/workflows/api.yml`. |
| `pipeline/` | `plypipe`: video → frames → camera solve (COLMAP) → floor and scale → walking grid → object labels → gsplat → SPZ. Also the job worker (`python -m plypipe.worker`), the Modal GPU worker (`pipeline/modal/ply_modal.py`), Windows worker PCs (`start.bat`) and a Kaggle notebook. |
| `docs/` | Capture SOP (also rendered at /ply/guide.html); [PROCESSING.md](docs/PROCESSING.md): how a run picks its own frame rate, resolution and splat budget, and how the camera solve resumes and refills; [LOCAL.md](docs/LOCAL.md): worker PCs; [MISTAKES.md](docs/MISTAKES.md): the checklist before any paid GPU run. |

## Licence and ownership

Ply is proprietary and confidential. Copyright (c) 2026 Ricco Marcelino. All rights reserved.
No use, copying, distribution or commercial exploitation is permitted without a written
agreement (see [LICENSE](LICENSE)). Contributions are accepted only under the
[Contributor Licence Agreement](CLA.md) (see [CONTRIBUTING.md](CONTRIBUTING.md)).

Third-party components keep their own licences; they are listed with their terms in
[NOTICE](NOTICE). The vendored editor (SuperSplat) and the isometric figure kit are MIT and
their licence texts ship beside them.
