#!/usr/bin/env bash
# CI only: the Python tools of the reference (pinned versions) and, with a directory, a translation model of
# tools/reference/models.json (the one place of the models and their revisions) downloaded at its pinned revision
# (licence checked on download) and converted to the IRIS format: <dir>/opus-<id>/ and <dir>/opus-<id>.iris (the
# name kept from the first OPUS-MT models, also for the others). A multilingual model gets its target label and pair
# into the config of the .iris file.
# Usage: tools/reference/prepare-opus.sh [dir [id [all|download|convert]]]   (id: en-sk – the default –, en-cs, ru-cs, …)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
venv=${IRIS_VENV:-/tmp/venv}
py=$venv/bin/python
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -f "$venv/.iris-tools" ]; then
  python3 -m venv "$venv" || { sudo apt-get install -y -q python3-venv && python3 -m venv "$venv"; }
  # every file is held by its SHA-256: everything from PyPI, then PyTorch (CPU) alone from its own index
  "$venv/bin/pip" install -q --require-hashes --only-binary=:all: -r "$here/requirements.txt"
  "$venv/bin/pip" install -q --require-hashes --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r "$here/requirements-torch.txt"
  "$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  touch "$venv/.iris-tools"
fi

[ $# -ge 1 ] || exit 0
dir=$1
id=${2:-en-sk}
step=${3:-all}
field() { python3 -I "$here/models.py" field "$id" "$1"; }
repo=$(field repo)
revision=$(field revision)
target=$(field target_token)
pair=$(field pair)
mkdir -p "$dir"
model=$dir/opus-$id
if [ "$step" != convert ]; then
  # once per directory: a model already downloaded at the pinned revision is not downloaded again
  if ! grep -qs "\"revision\": \"$revision\"" "$model/iris-source.json"; then
    rm -rf "$model"
    "$py" "$here/marian_reference.py" download "$repo" "$model" --revision "$revision"
  fi
fi
if [ "$step" != download ]; then
  "$py" "$here/marian_reference.py" convert "$model" "$model.iris" --pair "$pair" ${target:+--target-token "$target"}
fi
