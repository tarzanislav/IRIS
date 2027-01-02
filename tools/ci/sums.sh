#!/usr/bin/env bash
# The files that go from one job of a release to another, held by their sums: the job that makes them gives the sums
# as its output, which the files cannot change; the job that takes them checks that there is exactly this and no more.
#   sums.sh give FOLDER NAME        writes the output NAME of the step (the sums of every file in FOLDER)
#   sums.sh check FOLDER "$SUMS"    fails when a file is changed, missing or more
set -euo pipefail
# on Linux, on macOS (shasum) and in Git Bash alike
if command -v sha256sum >/dev/null; then sum() { sha256sum < "$1"; }; else sum() { shasum -a 256 < "$1"; }; fi
list() {
  (cd "$1" && find . -type f | sed 's|^\./||' | LC_ALL=C sort | while IFS= read -r file; do
    value=$(sum "$file")
    echo "${value%% *}  $file"
  done)
}
case "$1" in
  give)
    sums=$(list "$2")
    [ -n "$sums" ] || { echo "::error::$2 is empty"; exit 1; }
    { echo "$3<<END_OF_SUMS"; echo "$sums"; echo END_OF_SUMS; } >> "$GITHUB_OUTPUT"
    echo "$sums"
    ;;
  check)
    [ -n "$3" ] && [ "$(list "$2")" = "$3" ] || { echo "::error::the files in $2 are not those the earlier job made"; diff <(list "$2") <(echo "$3") || true; exit 1; }
    echo "$2: $(echo "$3" | wc -l) files as made"
    ;;
  *) echo "sums.sh give|check" >&2; exit 2 ;;
esac
