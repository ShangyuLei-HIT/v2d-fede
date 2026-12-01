#!/bin/sh
set -eu
# Prepare an isolated, read-only-after-bringup RoboTwin checkout for FEDE.
SRC_ROOT=${FEDE_REFERENCE_ROOT:-$(CDPATH= cd -- "$(dirname "$0")/../../renference/code/RoboTwin-2.0" && pwd)}
DEST_ROOT=${FEDE_ROBOTWIN_ROOT:-/workspace/robotwin_fede/RoboTwin-2.0}
PYTHON_BIN=${FEDE_ROBOTWIN_PYTHON:-/workspace/robotwin-venv/bin/python}
COMMIT=${FEDE_ROBOTWIN_COMMIT:-ea8b211}
mkdir -p "$(dirname "$DEST_ROOT")"
if [ ! -d "$DEST_ROOT/.git" ]; then
  git clone --no-local "$SRC_ROOT" "$DEST_ROOT"
fi
( cd "$DEST_ROOT" && git fetch --quiet --all || true && git checkout --quiet "$COMMIT" )
# A local asset tree can be mounted into the isolated checkout without copying
# gigabytes or mutating the reference repository.  This is opt-in so a fresh
# machine can use the official downloader instead.
if [ "${FEDE_LINK_ASSETS:-0}" = 1 ]; then
  ASSET_ROOT=${FEDE_ASSET_ROOT:-$SRC_ROOT/assets}
  for asset_dir in embodiments objects; do
    if [ -d "$ASSET_ROOT/$asset_dir" ] && [ ! -e "$DEST_ROOT/assets/$asset_dir" ]; then
      ln -s "$ASSET_ROOT/$asset_dir" "$DEST_ROOT/assets/$asset_dir"
    fi
  done
  # Keep the large asset tree shared, but materialize a tiny overlay for the
  # Aloha CuRobo YAMLs whose upstream snapshot contains an old absolute root.
  EMB="$DEST_ROOT/assets/embodiments"
  if [ "${FEDE_PATCH_ASSET_CONFIG:-1}" = 1 ] && [ -L "$EMB" ]; then
    EMB_REF=$(readlink -f "$EMB")
    mv "$EMB" "${EMB}_reference_link"
    mkdir -p "$EMB"
    for item in "$EMB_REF"/*; do
      name=$(basename "$item")
      if [ "$name" = "aloha-agilex" ]; then
        mkdir -p "$EMB/$name"
        for child in "$item"/*; do
          child_name=$(basename "$child")
          if [ "$child_name" = "curobo_left.yml" ] || [ "$child_name" = "curobo_right.yml" ]; then
            sed "s#${SRC_ROOT}#$DEST_ROOT#g; s#/workspace/homebody/renference/code/RoboTwin-2.0#$DEST_ROOT#g" \
              "$child" > "$EMB/$name/$child_name"
          else
            ln -s "$child" "$EMB/$name/$child_name"
          fi
        done
      else
        ln -s "$item" "$EMB/$name"
      fi
    done
  fi
fi
# Keep the reference checkout untouched; install the editable curobo source in the isolated env.
if [ -x "$PYTHON_BIN" ] && [ -d "$DEST_ROOT/envs/curobo/src/curobo" ]; then
  # Editable installs created from a different checkout leave a stale .pth.
  SITE="$($PYTHON_BIN -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)"
  if [ -n "$SITE" ]; then
    printf '%s\n' "$DEST_ROOT/envs/curobo/src" > "$SITE/__editable__.nvidia_curobo-0.0.0.pth"
  fi
fi
# RoboTwin's camera FPS path imports PyTorch3D.  Install the pinned upstream
# stable source build once; the worker also has a CPU fallback for hosts whose
# build lacks the CUDA extension (for example when nvcc is unavailable).
if [ "${FEDE_SKIP_PYTORCH3D:-0}" != 1 ] && [ -x "$PYTHON_BIN" ]; then
  if ! "$PYTHON_BIN" -c 'import pytorch3d' >/dev/null 2>&1; then
    "$PYTHON_BIN" -m pip install \
      'git+https://github.com/facebookresearch/pytorch3d.git@stable' \
      --no-build-isolation
  fi
fi
if [ "${FEDE_DOWNLOAD_ASSETS:-0}" = 1 ] && [ -x "$DEST_ROOT/scripts/_download_assets.sh" ]; then
  ( cd "$DEST_ROOT" && bash scripts/_download_assets.sh )
fi
printf '%s\n' "RoboTwin checkout ready at $DEST_ROOT" "Use tools/fede/check_worker_env.py --root $DEST_ROOT"
