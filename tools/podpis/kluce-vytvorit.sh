#!/usr/bin/env bash
# Makes the signing keys of the IRIS releases on USB sticks – only on a computer without a network, Debian 13 started
# from USB. The guide for the owner says what to prepare. Sticks by their labels: IRIS-PRENOS, IRIS-1, IRIS-2, IRIS-3.
#
#   bash kluce-vytvorit.sh                            (as root)
#   bash kluce-vytvorit.sh --skuska --priecinky DIR   a trial with folders in place of the sticks
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
command -v python3 >/dev/null || { echo "CHYBA: chýba python3 (použi Debian 13)." >&2; exit 1; }
# the program runs from memory, so that the stick it came on can be pulled out
work=$(mktemp -d /dev/shm/iris-podpis.XXXXXX)
cp "$here/podpis.py" "$here/podpisat.sh" "$work/"
cd /
# a font with Slovak letters on the plain console
if [ "${TERM:-}" = linux ]; then setfont Lat2-Terminus16 2>/dev/null || true; fi
exec python3 -I "$work/podpis.py" vytvorit "$@"
