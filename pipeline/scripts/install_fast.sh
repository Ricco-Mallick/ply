#!/usr/bin/env bash
# Fast GPU install (minutes, not an hour): prebuilt gsplat instead of compiling it.
#
# gsplat only publishes prebuilt wheels up to 1.5.3 (torch 2.4, CUDA 12.4, Python 3.10), and its training example
# wants a different package also called "pycolmap" (rmbrualla's parser). So training gets its own Python 3.10 venv
# (made by uv in seconds), while the rest of the pipeline stays on the machine's Python with the official
# pycolmap-cuda12 for SfM. plypipe's train stage runs the venv's python via PLY_TRAIN_PYTHON.
# Trade-off vs install_gpu.sh: no PPISP (gsplat 1.5.3 predates it); the trainer uses its per-image appearance model.
# Only fused-ssim / fused-bilagrid compile (small, a few minutes).
#
# Env: PLY_VENV (default /kaggle/working/venv310), PLY_GSPLAT_DIR (examples checkout), TORCH_CUDA_ARCH_LIST, PYTHON.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${PLY_VENV:-/kaggle/working/venv310}"
GSPLAT_DIR="${PLY_GSPLAT_DIR:-/opt/gsplat153}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5}"
export MAX_JOBS="${MAX_JOBS:-4}"
PY="${PYTHON:-python3}"
GSPLAT_WHL="https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl"
log() { printf '{"stage":"install","event":"progress","msg":"%s"}\n' "$*"; }

log "pipeline env: pycolmap-cuda12 4.2.1 + plypipe"
PYCOLMAP="pycolmap-cuda12==4.2.1"; [ -n "${PLY_CPU:-}" ] && PYCOLMAP="pycolmap==4.2.1"
$PY -m pip install -q uv huggingface_hub "$PYCOLMAP"  # hub: results storage (PLY_HF_REPO)
$PY -m pip install -q -e "$HERE"
# SAM 3 (people masks, labels) needs transformers 5; scipy for the scan registration (plypipe.scan)
if [ -z "${PLY_CPU:-}" ]; then $PY -m pip install -q "transformers>=5.19" scipy; fi
UV="$PY -m uv"

VPY="$VENV/bin/python"
train_venv() {
  log "training venv: python 3.10"
  [ -x "$VENV/bin/python" ] || $UV venv -q --python 3.10 "$VENV"
  VPY="$VENV/bin/python"
  $UV pip install -q --python "$VPY" setuptools wheel ninja

  # every later install is constrained, or gsplat's example requirements (torchmetrics) pull the newest torch (2.14,
  # CUDA 13), which the prebuilt gsplat 1.5.3 cannot load (found by the CPU rehearsal)
  printf 'torch==2.4.1\ntorchvision==0.19.1\nnumpy<2\n' > /tmp/ply-constraints.txt
  CON="-c /tmp/ply-constraints.txt"
  log "training venv: torch 2.4.1+cu124"
  # PLY_CPU=1 (rehearsal on a CPU machine): CPU builds, and no CUDA extension compiles; training runs as a dry run
  TORCH_INDEX=https://download.pytorch.org/whl/cu124; [ -n "${PLY_CPU:-}" ] && TORCH_INDEX=https://download.pytorch.org/whl/cpu
  $UV pip install -q --python "$VPY" torch==2.4.1 torchvision==0.19.1 --index-url "$TORCH_INDEX"

  log "training venv: prebuilt gsplat 1.5.3"
  $UV pip install -q --python "$VPY" $CON "$GSPLAT_WHL"
  if [ ! -d "$GSPLAT_DIR/examples" ]; then git clone -q --depth 1 --branch v1.5.3 https://github.com/nerfstudio-project/gsplat "$GSPLAT_DIR"; fi

  log "training venv: example requirements (fused-ssim, fused-bilagrid compile here)"
  grep -v -E '^#|^$|fused-ssim|fused-bilagrid' "$GSPLAT_DIR/examples/requirements.txt" > /tmp/ply-reqs153.txt
  $UV pip install -q --python "$VPY" $CON -r /tmp/ply-reqs153.txt
  FSSIM=$(grep -o 'git+https://github.com/rahul-goel/fused-ssim@[0-9a-f]*' "$GSPLAT_DIR/examples/requirements.txt")
  FBILA=$(grep -o 'git+https://github.com/harry7557558/fused-bilagrid@[0-9a-f]*' "$GSPLAT_DIR/examples/requirements.txt")
  if [ -z "${PLY_CPU:-}" ]; then
    if ! $UV pip install -q --python "$VPY" $CON --no-build-isolation "$FSSIM" "$FBILA"; then
      # the box's nvcc is newer than the CUDA torch 2.4.1 was built with (Kaggle: CUDA 13 since 2026-11): compile the
      # two small extensions with a CUDA 12.4 nvcc instead (torch only checks the major version)
      log "training venv: fused-ssim/fused-bilagrid did not compile with $(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*'): retrying with a CUDA 12 nvcc"
      # pip's nvidia-cuda-nvcc wheels carry no nvcc binary (ptxas only): use NVIDIA's apt packages (Kaggle runs as root)
      # any CUDA 12.x nvcc will do (torch only refuses another major version); the box's apt repo decides which
      SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo"
      pick() { apt-cache search --names-only '^cuda-nvcc-12-[0-9]+$' 2>/dev/null | awk '{print $1}' | sort -t- -k4,4n | tail -1; }
      PKG=$(pick)
      if [ -z "$PKG" ]; then
        . /etc/os-release; REPO="ubuntu${VERSION_ID//./}"
        curl -fsSL -o /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/$REPO/x86_64/cuda-keyring_1.1-1_all.deb"
        $SUDO dpkg -i /tmp/cuda-keyring.deb >/dev/null
        $SUDO apt-get update -qq >/dev/null
        PKG=$(pick)
      fi
      [ -n "$PKG" ] || { log "no CUDA 12 nvcc package in this box's apt repos"; return 1; }
      VER=${PKG#cuda-nvcc-}
      CH=/usr/local/cuda-${VER/-/.}
      log "training venv: installing $PKG"
      DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq --no-install-recommends "$PKG" "cuda-cudart-dev-$VER" "cuda-cccl-$VER" >/dev/null
      "$CH/bin/nvcc" --version | tail -1
      CUDA_HOME="$CH" PATH="$CH/bin:$PATH" $UV pip install -q --python "$VPY" $CON --no-build-isolation "$FSSIM" "$FBILA"
    fi
  fi
}
# the training venv is optional: a box that only runs the coverage stages (frames, people masks, camera solve, align)
# still works when it fails. Kaggle moved to CUDA 13 in 2026-11 and fused-ssim no longer compiles against torch cu124
if ! ( set -euo pipefail; train_venv ); then
  log "training venv FAILED: this box can run frames/sfm/align/occupancy only (train elsewhere)"
  touch "${VENV}.failed"
fi

log "check"
[ -f "${VENV}.failed" ] || "$VPY" - <<'PY'
import json, os, torch, gsplat
if not os.environ.get("PLY_CPU"):
    import fused_ssim  # noqa: F401
print(json.dumps({"stage": "install", "event": "done", "trainPython": "3.10", "torch": torch.__version__, "cuda": torch.version.cuda,
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "gsplat": gsplat.__version__}))
PY
$PY -c "import pycolmap, json; print(json.dumps({'stage': 'install', 'event': 'done', 'pycolmap': pycolmap.__version__}))"
