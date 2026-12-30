#!/usr/bin/env bash
# CI and release: the command line as one native file (NativeAOT) for a runtime identifier, built on a computer of
# that system (NativeAOT does not compile for another system), then tried: how to use it, the tokenizer, chrF of two
# small invented files, and a vault of invented pairs made and opened with a password from the input (AES-256-GCM of
# the system), and the vector instructions the file uses (iris version): AVX2 + FMA in the x64 file, SSE in the
# compatible x64 file for processors without AVX2 (win-x64-compat, linux-x64-compat), NEON on arm64. The tried file is
# copied into the folder (iris.exe on Windows, iris elsewhere).
# Usage: tools/ci/native.sh <win-x64|win-x64-compat|linux-x64|linux-x64-compat|linux-arm64|osx-arm64|osx-x64> <folder>
set -euo pipefail
rid=$1
target=$2
exe=iris
case "$rid" in win-*) exe=iris.exe ;; esac
runtime=${rid%-compat}
compat=false
expected='AVX2 + FMA'
[ "$runtime" = "$rid" ] || { compat=true; expected='SSE (128-bit)'; }
case "$runtime" in *-arm64) expected='NEON (128-bit)' ;; esac
publish=out/native-publish-$rid
work=out/native-smoke-$rid
rm -rf "$publish" "$work"
mkdir -p "$work" "$target"
fail() {
  echo "::error title=Native build ($rid)::$*"
  exit 1
}

# the core in Rust as a static library that becomes a part of the file (native/, docs/jadro-rust.md); on Windows with the
# static C runtime, as NativeAOT has it
library=native/target/release/libiris_core.a
case "$rid" in win-*) library=native/target/release/iris_core.lib; export RUSTFLAGS='-C target-feature=+crt-static' ;; esac
cargo build --release --locked --lib --manifest-path native/Cargo.toml
[ -f "$library" ] || fail "cargo made no $library"
bash tools/ci/dotnet.sh publish src/Iris.Cli -c Release -r "$runtime" -p:PublishAot=true -p:IrisCompat=$compat \
  "-p:IrisRustCore=$(cd "$(dirname "$library")" && { pwd -W 2> /dev/null || pwd; })/$(basename "$library")" -o "$publish"
iris=$publish/$exe
[ -f "$iris" ] || fail "the publish made no $exe"
if command -v file > /dev/null; then file "$iris"; fi

# without arguments: how to use it, exit code 2
status=0
"$iris" > "$work/usage.txt" 2>&1 || status=$?
[ "$status" -eq 2 ] || fail "iris without arguments ended with $status (2 expected)"
grep -q 'iris translate' "$work/usage.txt" || fail "iris without arguments did not show how to use it"

# the version and the vector instructions of this file (the runners have AVX2 and FMA)
version=$("$iris" version | tr -d '\r')
echo "$version"
[[ $version == *"vectors $expected;"* ]] || fail "the file uses other vector instructions than $expected: $version"

# both cores are inside and translate the same: two small random models, en → cs → sk
[[ $version == *"Rust core "* ]] || fail "the core in Rust is not in the file: $version"
mkdir -p "$work/models" "$work/home"
cp native/testdata/mala-f32.iris "$work/models/en-cs.iris"
cp native/testdata/mala-int8.iris "$work/models/cs-sk.iris"
for core in csharp rust; do
  printf '%s' '{"lines":["The film premiere is tonight. IRIS festival!","","night night night"]}' |
    IRIS_HOME="$work/home" "$iris" lines --models "$work/models" --from en --to sk --core $core > "$work/$core.json" 2> "$work/$core.log" ||
    fail "iris lines --core $core: $(cat "$work/$core.json" "$work/$core.log")"
done
# only the name of the core may differ
sed 's/"core":"[^"]*"/"core":""/' "$work/csharp.json" > "$work/csharp-lines.json"
sed 's/"core":"[^"]*"/"core":""/' "$work/rust.json" > "$work/rust-lines.json"
grep -q '"core":"rust ' "$work/rust.json" || fail "the provenance does not name the core in Rust: $(cat "$work/rust.json")"
cmp "$work/csharp-lines.json" "$work/rust-lines.json" || fail "the cores translate differently: $(cat "$work/csharp.json" "$work/rust.json")"

# the tokenizer (SentencePiece, NFKC)
"$iris" tokenize tests/Iris.Tests/testdata/tokenizer/nfkc.model "The premiere is tonight."

# chrF: a text against itself 100, a changed text less
printf '%s\n' 'The cat sat on the mat.' 'A little house stands by the river.' > "$work/references.txt"
printf '%s\n' 'The cat sits on the mat.' 'A small house stands by the river.' > "$work/translations.txt"
same=$("$iris" chrf "$work/references.txt" "$work/references.txt" | tr -d '\r')
other=$("$iris" chrf "$work/translations.txt" "$work/references.txt" | tr -d '\r')
echo "$same | $other"
[[ $same == 'chrF2 100.00 (2 sentences)' ]] || fail "chrF of a text against itself: $same"
if ! [[ $other =~ ^chrF2\ ([0-9]+)\.[0-9]+\ \(2\ sentences\)$ ]] || ((BASH_REMATCH[1] < 1 || BASH_REMATCH[1] > 99)); then
  fail "chrF of a changed text: $other"
fi

# a vault: six invented pairs, the password from the input (twice when made), opened again; a wrong one refused
printf '%s\t%s\n' 'Good morning.' 'Dobré ráno.' 'The train is late.' 'Vlak mešká.' 'Where is the library?' 'Kde je knižnica?' \
  'I like green tea.' 'Mám rád zelený čaj.' 'The window is open.' 'Okno je otvorené.' 'We meet at noon.' 'Stretneme sa na obed.' \
  > "$work/pairs.tsv"
password='an invented password of the smoke test'
printf '%s\n%s\n' "$password" "$password" | "$iris" vault create "$work/pairs.tsv" "$work/smoke.irisvault" --tag smoke
[ "$(head -c 8 "$work/smoke.irisvault")" = IRISVLT1 ] || fail "the vault does not begin as a vault"
"$iris" vault info "$work/smoke.irisvault"
check=$(printf '%s\n' "$password" | "$iris" vault check "$work/smoke.irisvault" | tr -d '\r')
echo "$check"
if ! [[ $check =~ whole:\ ([0-9]+)\ pairs\ to\ learn\ from,\ ([0-9]+)\ only ]] || ((BASH_REMATCH[1] + BASH_REMATCH[2] != 6)); then
  fail "the vault did not open whole: $check"
fi

if printf '%s\n' 'not the password of the vault' | "$iris" vault check "$work/smoke.irisvault" > /dev/null 2>&1; then
  fail "a wrong password opened the vault"
fi

rm -rf "$work"
cp "$iris" "$target/$exe"
bytes=$(wc -c < "$target/$exe" | tr -d ' ')
size=$(awk -v b="$bytes" 'BEGIN { printf "%.1f", b / 1048576 }')
echo "::notice title=iris ($rid)::one native file (NativeAOT), $size MB ($bytes bytes), built and tried on $(uname -sm): vectors $expected, usage, tokenizer, chrF, vault (AES-256-GCM) made, opened, wrong password refused"
