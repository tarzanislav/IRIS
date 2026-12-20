#!/usr/bin/env bash
# Spoken Russian (tools/reference/spoken.py, invented sentences) through `iris lines` with the packs of a folder: ru→cs
# and ru→sk with the beams of the models, with terms (spoken/terms-*.tsv), and greedy – chrF2, sense kept, time. Only reported, no
# gate: the set is small (one sentence is 0.8 %). Usage: tools/reference/spoken.sh <folder with ru-cs and cs-sk packs>
set -euo pipefail
models=$1
here=$(cd "$(dirname "$0")" && pwd)
iris=${IRIS:-dotnet src/Iris.Cli/bin/Release/net10.0/iris.dll}
work=$(mktemp -d)
export IRIS_HOME=$work/home
mkdir -p "$IRIS_HOME"
cp "$here"/spoken/terms-*.tsv "$IRIS_HOME/"
summary() { echo "$@" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"; }
spoken() { python3 -I "$here/spoken.py" "$@"; }

spoken check
spoken source > "$work/source.json"
count=$(spoken text cs | wc -l)
summary "### Spoken sentences ($count, invented)"
summary ""
summary "| direction | search | chrF2 | sense kept | s per sentence |"
summary "|---|---|---|---|---|"
for target in cs sk; do
  spoken text "$target" > "$work/reference.$target"
  for search in beam terms greedy; do
    out=$work/$target-$search
    case $search in
      beam) options=(--no-glossary) ;;
      terms) options=() ;;
      greedy) options=(--no-glossary --greedy) ;;
    esac
    start=$(date +%s.%N)
    $iris lines --models "$models" --from ru --to "$target" --no-memory "${options[@]}" \
      < "$work/source.json" > "$out.json" 2> "$out.log" || { cat "$out.json"; tail -3 "$out.log"; exit 1; }
    end=$(date +%s.%N)
    spoken text "$target" "$out.json" > "$out.txt"
    chrf=$($iris chrf "$out.txt" "$work/reference.$target" | grep -oP '^chrF2 \K[0-9.]+')
    speed=$(awk -v a="$start" -v b="$end" -v n="$count" 'BEGIN { printf "%.2f", (b - a) / n }')
    spoken score "$target" "$out.json" --show > "$out.score"
    kept=$(head -1 "$out.score")
    echo "ru→$target $search: chrF2 $chrf, $speed s per sentence"
    cat "$out.score"
    echo "::notice title=spoken ru→$target $search::chrF2 $chrf, $kept; $speed s per sentence"
    summary "| ru→$target | $search | $chrf | $(grep -oP 'kept in \K[^:]*' <<< "$kept") | $speed |"
  done
  spoken compare "$target" "$work/$target-beam.json" "$work/$target-greedy.json"
done
summary ""
rm -rf "$work"
