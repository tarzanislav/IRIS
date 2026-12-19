#!/usr/bin/env bash
# CI only: a chain of translation models of tools/reference/models.json measured on FLORES-200 devtest (e.g. ru→cs→sk
# or the route cs→en→sk), from the source language of the first model to the target of the last:
#  – transformers (float32, the beams of each model, in batches), step by step
#  – IRIS as other programs call it: `iris lines` with only the int8 files of the chain in its folder (so it takes this
#    route), the model's beams and greedy, without memory and glossary; the time of each run
# chrF2 of each step's output against FLORES of its language, too. FLORES-200 (CC BY-SA 4.0) is only measured with.
# Usage: tools/reference/chain.sh <id> <id>...   e.g. ru-cs cs-sk-bidi
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=/tmp/venv/bin/python
iris="dotnet src/Iris.Cli/bin/Release/net10.0/iris.dll"
field() { python3 -I "$here/models.py" field "$1" "$2"; }
python3 -I "$here/models.py" check
declare -A FLORES=([en]=eng_Latn [sk]=slk_Latn [cs]=ces_Latn [ru]=rus_Cyrl)
name=$(echo "$*" | tr ' ' '+')
folder=/tmp/chain-$name
rm -rf "$folder" && mkdir -p "$folder"
export IRIS_HOME=/tmp/chain-home-$name
summary() { echo "$@" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"; }
chrf() { $iris chrf "$1" "$2" | grep -oP '^chrF2 \K[0-9.]+'; }

first=$(field "$1" pair)
from=${first%-*}
languages=("$from")
for id in "$@"; do
  pair=$(field "$id" pair)
  languages+=("${pair#*-}")
done
to=${languages[-1]}
codes=()
for language in "${languages[@]}"; do codes+=("${FLORES[$language]}"); done
bash "$here/flores.sh" "${codes[@]}"
source_text=/tmp/flores/${FLORES[$from]}.devtest
reference=/tmp/flores/${FLORES[$to]}.devtest
count=$(wc -l < "$source_text")

# transformers, step by step; the int8 files of IRIS into the chain's folder
text=$source_text
hf_seconds=0
steps=()
for id in "$@"; do
  pair=$(field "$id" pair)
  target=$(field "$id" target_token)
  bash "$here/prepare-opus.sh" /tmp "$id"
  [ -f "/tmp/opus-$id-int8.iris" ] || $iris quantize "/tmp/opus-$id.iris" "/tmp/opus-$id-int8.iris"
  cp "/tmp/opus-$id-int8.iris" "$folder/$(field "$id" file)"
  "$py" "$here/marian_reference.py" translate "/tmp/opus-$id" "$text" "/tmp/chain-$name-$pair-hf.txt" \
    ${target:+--target-token "$target"} | tee /tmp/chain-hf.txt
  hf_seconds=$(awk -v a="$hf_seconds" -v b="$(grep -oP ', \K[0-9]+(?= s, )' /tmp/chain-hf.txt)" 'BEGIN { print a + b }')
  text=/tmp/chain-$name-$pair-hf.txt
  steps+=("$id ${pair%-*}→${pair#*-} $(chrf "$text" "/tmp/flores/${FLORES[${pair#*-}]}.devtest")")
done
hf=$(chrf "$text" "$reference")
ls -la "$folder"

# IRIS as `iris lines`: the model's beams, then greedy
lines() { # lines <out> [options]
  local out=$1 start end
  shift
  start=$(date +%s.%N)
  python3 -c 'import json, sys; print(json.dumps({"lines": open(sys.argv[1], encoding="utf-8").read().splitlines()}, ensure_ascii=False))' "$source_text" |
    $iris lines --models "$folder" --from "$from" --to "$to" --no-memory --no-glossary "$@" 2>/dev/null > "$out.json"
  end=$(date +%s.%N)
  python3 -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); print(" ".join(d["route"]), file=sys.stderr); print("\n".join(d["lines"]))' "$out.json" > "$out"
  awk -v a="$start" -v b="$end" -v n="$count" 'BEGIN { printf "%.3f", (b - a) / n }'
}
beam_speed=$(lines "/tmp/chain-$name-iris-beam.txt")
route=$(python3 -c 'import json, sys; print(" → ".join(json.load(open(sys.argv[1], encoding="utf-8"))["route"]))' "/tmp/chain-$name-iris-beam.txt.json")
beam=$(chrf "/tmp/chain-$name-iris-beam.txt" "$reference")
greedy_speed=$(lines "/tmp/chain-$name-iris-greedy.txt" --greedy)
greedy=$(chrf "/tmp/chain-$name-iris-greedy.txt" "$reference")
hf_speed=$(awk -v s="$hf_seconds" -v n="$count" 'BEGIN { printf "%.3f", s / n }')

echo "::notice title=chain $from→$to ($*)::FLORES-200 devtest chrF2: transformers float32 $hf ($hf_speed s per sentence); IRIS int8 (route $route) beams of the models $beam ($beam_speed s per sentence), greedy $greedy ($greedy_speed s per sentence); steps of transformers: ${steps[*]}"
summary "### chain $from→$to: $*"
summary ""
summary "| FLORES-200 devtest $from→$to | chrF2 | s per sentence |"
summary "|---|---|---|"
summary "| transformers float32 (beams of the models, batches of 16) | $hf | $hf_speed |"
summary "| IRIS int8 \`iris lines\` (route $route, beams of the models) | $beam | $beam_speed |"
summary "| IRIS int8 \`iris lines\` (greedy) | $greedy | $greedy_speed |"
summary ""
summary "Steps of transformers (chrF2 of each step's output against FLORES of its language):"
for step in "${steps[@]}"; do summary "- $step"; done
summary ""
