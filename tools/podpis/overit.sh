#!/usr/bin/env bash
# Checks a downloaded release of IRIS: both signatures of the manifest and the sums of the files. Needs OpenSSL 3.5
# or newer (Debian 13) and python3; no secret key, so it may run on a computer in the network.
#
#   bash overit.sh FOLDER [--kluce release-keys.txt] [--len-stiahnute] [--len-podpis]
#   bash overit.sh --odtlacok [--kluce release-keys.txt]     only the fingerprint of the public keys
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
command -v python3 >/dev/null || { echo "CHYBA: chýba python3." >&2; exit 1; }
exec python3 -I "$here/podpis.py" overit "$@"
