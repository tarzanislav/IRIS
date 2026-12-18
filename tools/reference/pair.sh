#!/usr/bin/env bash
# CI only: one translation model of tools/reference/models.json checked the way a language pack is:
#  1. licence (on download) and the quality of transformers itself (float32, the model's beams, in batches) on
#     FLORES-200 devtest – measured before the conversion, so a model the core cannot run yet still gets its number
#  2. conversion (refused with what differs when the core cannot run the model)
#  3. the own core against the reference on 200 invented sentences (greedy ≥ 99 %, beam ≥ 95 %; sentences in another
#     source language are the invented English ones translated by the model en-<source> of the table; a multilingual
#     model gets its target label from the core, the reference ids start with it)
#  4. an int8 copy and its quality and speed on FLORES-200 devtest: float32 and int8 with the model's beams, int8
#     greedy (gate: int8 at most 0.5 chrF below float32)
# FLORES-200 (CC BY-SA 4.0) is only measured with, never stored or learned from. Usage: tools/reference/pair.sh <id>
set -euo pipefail
id=$1
here=$(cd "$(dirname "$0")" && pwd)
py=/tmp/venv/bin/python
iris="dotnet src/Iris.Cli/bin/Release/net10.0/iris.dll"
field() { python3 -I "$here/models.py" field "$1" "$2"; }
python3 -I "$here/models.py" check
pair=$(field "$id" pair)
target=$(field "$id" target_token)
src=${pair%-*}
tgt=${pair#*-}
declare -A FLORES=([en]=eng_Latn [sk]=slk_Latn [cs]=ces_Latn [ru]=rus_Cyrl)
[ -n "${FLORES[$src]:-}" ] && [ -n "${FLORES[$tgt]:-}" ] || { echo "::error::no FLORES code for $pair"; exit 1; }
bash "$here/flores.sh" "${FLORES[$src]}" "${FLORES[$tgt]}"
source_text=/tmp/flores/${FLORES[$src]}.devtest
reference=/tmp/flores/${FLORES[$tgt]}.devtest
chrf() { grep -oP '^chrF2 \K[0-9.]+' "$1"; }
per_sentence() { awk -v s="$(grep -oP '^chrF2 .*, \K[0-9]+(?= s\))' "$1")" -v n="$(wc -l < "$source_text")" 'BEGIN { printf "%.3f", s / n }'; }
summary() { echo "$@" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"; }

# 1. licence, transformers on FLORES-200
bash "$here/prepare-opus.sh" /tmp "$id" download
"$py" "$here/marian_reference.py" translate "/tmp/opus-$id" "$source_text" "/tmp/flores-$id-hf.txt" \
  ${target:+--target-token "$target"} | tee "/tmp/hf-$id.txt"
$iris chrf "/tmp/flores-$id-hf.txt" "$reference" | tee "/tmp/hf-chrf-$id.txt"
hf=$(chrf "/tmp/hf-chrf-$id.txt")
hf_how=$(grep -oP '^transformers: [0-9]+ sentences, \K.*(?=, [0-9]+ s, )' "/tmp/hf-$id.txt")
hf_speed=$(grep -oP '\K[0-9.]+(?= s per sentence)' "/tmp/hf-$id.txt")
license=$(grep -oP '"license": "\K[^"]+' "/tmp/opus-$id/iris-source.json")
revision=$(grep -oP '"revision": "\K[^"]+' "/tmp/opus-$id/iris-source.json")
repo=$(field "$id" repo)
echo "::notice title=$id transformers::FLORES-200 devtest chrF2 $hf (float32, $hf_how; $hf_speed s per sentence)"
summary "### $id – $repo ($src→$tgt${target:+, label $target})"
summary ""
summary "licence $license; revision \`$revision\`"
summary ""
summary "| FLORES-200 devtest | chrF2 | s per sentence |"
summary "|---|---|---|"
summary "| transformers float32 ($hf_how) | $hf | $hf_speed |"

# 2. conversion
bash "$here/prepare-opus.sh" /tmp "$id" convert

# 3. the core against the reference
via=()
if [ "$src" != en ]; then
  bash "$here/prepare-opus.sh" /tmp "en-$src" download
  via=(--via "/tmp/opus-en-$src")
  via_token=$(field "en-$src" target_token)
  [ -z "$via_token" ] || via+=(--via-token "$via_token")
fi
"$py" "$here/marian_reference.py" reference "/tmp/opus-$id" "/tmp/opus-$id.json" --count 200 "${via[@]}" \
  ${target:+--target-token "$target"}
bash "$here/verify.sh" "/tmp/opus-$id.iris" "/tmp/opus-$id.json" --min-greedy 0.99 --min-beam 0.95

# 4. int8, quality and speed of the core
$iris quantize "/tmp/opus-$id.iris" "/tmp/opus-$id-int8.iris"
$iris score "/tmp/opus-$id.iris" "$source_text" "$reference" | tee "/tmp/score-$id-f32.txt"
$iris score "/tmp/opus-$id-int8.iris" "$source_text" "$reference" | tee "/tmp/score-$id-int8.txt"
$iris score "/tmp/opus-$id-int8.iris" "$source_text" "$reference" --greedy | tee "/tmp/score-$id-int8-greedy.txt"
f32=$(chrf "/tmp/score-$id-f32.txt")
q8=$(chrf "/tmp/score-$id-int8.txt")
greedy=$(chrf "/tmp/score-$id-int8-greedy.txt")
beams=$(grep -oP '^chrF2 .*sentences, \K(beam [0-9]+|greedy)' "/tmp/score-$id-int8.txt")
size=$(du -m "/tmp/opus-$id-int8.iris" | cut -f1)
summary "| IRIS float32 ($beams) | $f32 | $(per_sentence "/tmp/score-$id-f32.txt") |"
summary "| IRIS int8 ($beams) | $q8 | $(per_sentence "/tmp/score-$id-int8.txt") |"
summary "| IRIS int8 (greedy) | $greedy | $(per_sentence "/tmp/score-$id-int8-greedy.txt") |"
summary ""
summary "int8 file $size MB; IRIS one sentence at a time on $(nproc) processors, transformers in batches of 16"
summary ""
echo "::notice title=$id IRIS::FLORES-200 devtest chrF2 float32 $f32, int8 $q8 ($beams, $(per_sentence "/tmp/score-$id-int8.txt") s per sentence), int8 greedy $greedy ($(per_sentence "/tmp/score-$id-int8-greedy.txt") s per sentence); transformers $hf; int8 $size MB"
if ! awk -v a="$f32" -v b="$hf" 'BEGIN { d = a - b; exit !(d <= 1 && d >= -1) }'; then
  echo "::warning title=$id::IRIS float32 chrF2 $f32 differs from transformers $hf by more than 1"
fi
if awk -v a="$q8" -v b="$f32" 'BEGIN { exit !(a >= b - 0.5) }'; then
  echo "::notice title=$id PASSED::FLORES-200 devtest chrF2 float32 $f32, int8 $q8; int8 $size MB; licence $license; revision $revision"
else
  echo "::error title=$id FAILED::int8 chrF2 $q8 is more than 0.5 below float32 $f32"
  exit 1
fi
