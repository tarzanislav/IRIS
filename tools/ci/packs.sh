#!/usr/bin/env bash
# Release: the catalog of language packs (packs.json) for the model files in a folder, read by the application of the
# same version. Usage: tools/ci/packs.sh <folder> <id>...   (ids of tools/reference/models.json; the file, direction,
# source and authors of each come from the table, the licence from the provenance inside the file, which must have been
# made from the table's repository and revision). With OCR_FILE (a file in the folder) and OCR_SOURCE set, the catalog
# also offers the OCR model.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python3 -I "$here/../reference/models.py" catalog "$@"
