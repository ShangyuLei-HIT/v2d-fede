#!/usr/bin/env bash
# Idempotent RoboTwin v1 setup.  The reference checkout is never written.
set -euo pipefail

REFERENCE_ROOT="${CAP_REFERENCE_ROOT:-$(cd "$(dirname "$0")/../../renference/code/RoboTwin-2.0" && pwd)}"
CAP_ROOT="${CAP_ROBOTWIN_ROOT:-/workspace/robotwin_cap}"
CAP_PUBLIC_ROOT="${CAP_PUBLIC_ROOT:-/workspace/robotwin_cap}"
ROBOTWIN_ROOT="${CAP_ROOT}/RoboTwin-2.0"
if [[ -n "${CAP_MINIFORGE_ROOT:-}" ]]; then
  MINIFORGE_ROOT="$CAP_MINIFORGE_ROOT"
elif [[ -x "${CAP_ROOT}/miniforge3/bin/conda" ]]; then
  MINIFORGE_ROOT="${CAP_ROOT}/miniforge3"
else
  MINIFORGE_ROOT="${CAP_PUBLIC_ROOT}/miniforge3"
fi
ENV_NAME="${CAP_CONDA_ENV:-robotwin310}"
ENV_PREFIX="${CAP_ROOT}/envs/${ENV_NAME}"
PUBLIC_ENV_PREFIX="${CAP_PUBLIC_ROOT}/envs/${ENV_NAME}"
COMMIT="${CAP_ROBOTWIN_COMMIT:-ea8b211}"
MARKER="${CAP_ROOT}/.setup-${COMMIT}"
INSTALL_MARKER="${CAP_ROOT}/.install-${COMMIT}"
MINIFORGE_URL="${CAP_MINIFORGE_URL:-https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh}"
for storage_mount in /workspace /workspace; do
  [[ "$(findmnt -n -T "$storage_mount" -o FSTYPE)" = gpfs ]] || {
    printf 'Expected GPFS mount: %s; setup stopped.\n' "$storage_mount" >&2
    exit 1
  }
done
mkdir -p "$CAP_ROOT" "$CAP_PUBLIC_ROOT"
# Existing environments retain their entry paths. New isolated environments,
# installers, and package caches are created on Public, without a quota fallback.
export CONDA_ENVS_PATH="${CAP_PUBLIC_ROOT}/envs"
export CONDA_PKGS_DIRS="${CAP_CONDA_PKGS_DIR:-${CAP_PUBLIC_ROOT}/conda-pkgs}"
mkdir -p "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS"

if [[ ! -d "$ROBOTWIN_ROOT/.git" ]]; then
  git clone --no-local "$REFERENCE_ROOT" "$ROBOTWIN_ROOT"
fi
( cd "$ROBOTWIN_ROOT"; git fetch --quiet --all || true; git checkout --quiet "$COMMIT" )

if [[ ! -x "$MINIFORGE_ROOT/bin/conda" ]]; then
  installer="${CAP_PUBLIC_ROOT}/Miniforge3.sh"
  if [[ ! -s "$installer" ]]; then
    curl -fL "$MINIFORGE_URL" -o "$installer"
  fi
  bash "$installer" -b -p "$MINIFORGE_ROOT"
fi
# shellcheck disable=SC1091
source "$MINIFORGE_ROOT/etc/profile.d/conda.sh"
conda config --system --add channels conda-forge >/dev/null
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  if [[ -e "$ENV_PREFIX" || -L "$ENV_PREFIX" ]]; then
    printf 'Existing incomplete environment preserved: %s\n' "$ENV_PREFIX" >&2
    exit 1
  fi
  if [[ ! -x "$PUBLIC_ENV_PREFIX/bin/python" ]]; then
    conda create -y -p "$PUBLIC_ENV_PREFIX" python=3.10 pip
  fi
  mkdir -p "$(dirname "$ENV_PREFIX")"
  ln -sT "$PUBLIC_ENV_PREFIX" "$ENV_PREFIX"
fi
CONDA_RUN=(conda run --no-capture-output -p "$ENV_PREFIX")
"${CONDA_RUN[@]}" python -m pip install --upgrade pip
# CuRobo compilation must use the conda CUDA 12.1 toolkit, not a host nvcc.
conda install -y -p "$ENV_PREFIX" -c nvidia cuda-toolkit=12.1
if [[ -f "$ROBOTWIN_ROOT/scripts/requirements.txt" ]]; then
  "${CONDA_RUN[@]}" python -m pip install -r "$ROBOTWIN_ROOT/scripts/requirements.txt"
fi
if [[ -f "$ROBOTWIN_ROOT/scripts/_install.sh" && ! -f "$INSTALL_MARKER" ]]; then
  # _install.sh is not idempotent upstream (it clones CuRobo).  Run it once,
  # then record a marker so reruns remain safe and inexpensive.
  ( cd "$ROBOTWIN_ROOT"; "${CONDA_RUN[@]}" bash scripts/_install.sh )
  touch "$INSTALL_MARKER"
fi
if [[ -d "$ROBOTWIN_ROOT/envs/curobo" && ! -f "$INSTALL_MARKER" ]]; then
  "${CONDA_RUN[@]}" python -m pip install -e "$ROBOTWIN_ROOT/envs/curobo"
fi
# The upstream urdf_loader patch is applied only in the isolated environment.
if [[ -f "$ROBOTWIN_ROOT/scripts/patch_urdf_loader.py" ]]; then
  "${CONDA_RUN[@]}" python "$ROBOTWIN_ROOT/scripts/patch_urdf_loader.py"
fi
if [[ "${CAP_DOWNLOAD_ASSETS:-0}" == 1 && -f "$ROBOTWIN_ROOT/scripts/_download_assets.sh" ]]; then
  # The upstream checkout stores this helper without an executable bit.
  # It also omits ``set -e``; use bash -e so quota/network failures cannot be
  # mistaken for a successful setup marker.
  ( cd "$ROBOTWIN_ROOT"; "${CONDA_RUN[@]}" bash -e scripts/_download_assets.sh )
fi
printf '%s\n' "$ROBOTWIN_ROOT" > "$CAP_ROOT/robotwin_root"
printf '%s\n' "$ENV_PREFIX/bin/python" > "$CAP_ROOT/robotwin_python"
touch "$MARKER"
printf '%s\n' "RoboTwin checkout: $ROBOTWIN_ROOT" "Conda environment: $ENV_NAME" "Setup marker: $MARKER"
