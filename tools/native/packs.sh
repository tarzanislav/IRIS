#!/usr/bin/env bash
# The packs of ru→cs and cs→sk and the native command line of the last release with the C# core only (0.6.3), checked
# by SHA-256 – what the Rust core is compared with (tools/native/compare.py).
# Usage: tools/native/packs.sh <system, e.g. linux-x64> <folder>   → <folder>/models, <folder>/iris[.exe]
set -euo pipefail
system=$1 folder=$2
release=https://github.com/tarzanislav/IRIS/releases/download/v0.6.3
case $system in
  linux-x64) archive=tar.gz sum=23f4893facbe62e2df21b48f6082ad145d6ba094e68696b565b0198488cc8711 ;;
  linux-x64-compat) archive=tar.gz sum=66580b67e9bcfa9b27ee40026408fb295547549ff641040aeee9b7e3e36dc253 ;;
  linux-arm64) archive=tar.gz sum=c93240ccc637a6105dae69426fc9624de12e02d938cede0501384d311d69339b ;;
  osx-arm64) archive=tar.gz sum=935369f51ecac8eba43b7430e547d491c2ab3b09753e8e32677295af4544fd37 ;;
  win-x64) archive=zip sum=505b279c392141ceb48b815383a8068b87b4e9a099a1f7173fa54474e342ccdd ;;
  *) echo "unknown system $system" >&2; exit 1 ;;
esac
get() { # name, sum, folder
  curl -sSfL --retry 3 "$release/$1" -o "$3/$1"
  # the sha256sum of macOS does not read the list from a pipe, Git Bash has no shasum
  if command -v shasum >/dev/null; then echo "$2  $3/$1" | shasum -a 256 -c -; else echo "$2  $3/$1" | sha256sum -c -; fi
}
mkdir -p "$folder/models"
get opus-mt-tc-big-zle-zlw-ru-cs-int8.iris 701a41dab5b8d46439375c1e85d0dac2d44b5af2e9f51f0a13c4b4871d34291a "$folder/models"
get multislav-bidi-ces-slk-cs-sk-int8.iris 34a516fa17ce20900a69770b9ff7c00fe5268de9223e2cfead98ab497aa5f4e8 "$folder/models"
get "iris-0.6.3-$system.$archive" "$sum" "$folder"
# Git Bash has no unzip, the tar of Windows reads zip
if [ "$archive" = zip ]; then "$SYSTEMROOT/System32/tar.exe" -xf "$folder/iris-0.6.3-$system.zip" -C "$folder"; else tar xzf "$folder/iris-0.6.3-$system.tar.gz" -C "$folder"; fi
