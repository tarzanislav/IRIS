#!/usr/bin/env bash
# Signs iris-network-manifest.json on the stick IRIS-PRENOS with the keys of the owner (IRIS-1) – only on a computer
# without a network, Debian 13 started from USB. Writes iris-network-manifest.sig beside the manifest. Run it from the
# stick with the keys (kluce-vytvorit.sh put it there), not from IRIS-PRENOS, which visits computers in the network.
#
#   bash podpisat.sh                 the main pair (IRIS-1)
#   bash podpisat.sh --zalozny       the backup pair (IRIS-2)
#   bash podpisat.sh --kopia         the keys from the copy (IRIS-3), also with --zalozny
#   bash podpisat.sh --manifest F    another file on IRIS-PRENOS (practice)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
command -v python3 >/dev/null || { echo "CHYBA: chýba python3 (použi Debian 13)." >&2; exit 1; }
work=$(mktemp -d /dev/shm/iris-podpis.XXXXXX)
cp "$here/podpis.py" "$work/"
cd /
# a font with Slovak letters on the plain console
if [ "${TERM:-}" = linux ]; then setfont Lat2-Terminus16 2>/dev/null || true; fi
exec python3 -I "$work/podpis.py" podpisat "$@"
