"""The manifest of a release of IRIS (iris-network-manifest.json), which the owner signs outside GitHub: every file of
the release with its size and SHA-256. Made as the last file, standard library only.

  manifest.py FOLDER VERSION COMMIT     writes FOLDER/iris-network-manifest.json
  manifest.py keys FILE                 the public keys of the releases are filled in and are not trial keys"""
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

NAME = "iris-network-manifest.json"
# without these a server, a computer of the network or the console could not be updated
NEEDED = ("SHA256SUMS.txt", "iris-agent-win-x64.exe", "iris-console-win-x64.exe", "iris-hub-linux-arm64", "iris-hub-linux-x64")


def fail(text):
    print(f"::error title=manifest::{text}")
    raise SystemExit(1)


def make(folder, version, commit):
    if not re.fullmatch(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2}", version) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        fail("the version or the commit has another form")
    files = []
    for path in sorted(folder.iterdir(), key=lambda path: path.name):
        if not path.is_file() or path.is_symlink() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", path.name):
            fail(f"{path.name} cannot be in a release")
        if path.name.startswith("iris-network-manifest"):
            fail(f"{path.name} is already there")
        with open(path, "rb") as file:
            files.append({"name": path.name, "size": path.stat().st_size, "sha256": hashlib.file_digest(file, "sha256").hexdigest()})
    missing = [name for name in NEEDED if name not in {file["name"] for file in files}]
    if missing:
        fail(f"missing in the release: {', '.join(missing)}")
    created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    value = {"format": 2, "product": "iris-network", "version": version, "commit": commit, "created": created, "files": files}
    with open(folder / NAME, "x", encoding="ascii", newline="\n") as file:
        file.write(json.dumps(value, indent=1) + "\n")


def keys(path):
    data = path.read_bytes()
    if not re.fullmatch(rb"p384-main=04[0-9a-f]{192}\nslhdsa-main=[0-9a-f]{64}\np384-backup=04[0-9a-f]{192}\nslhdsa-backup=[0-9a-f]{64}\n", data):
        fail(f"{path.name} does not hold the public keys of the owner – without them no program would accept a release")
    values = [line.split("=")[1] for line in data.decode().splitlines()]
    if len(set(values)) != 4:
        fail(f"{path.name} repeats a key")
    trial = "".join(file.read_text("utf-8") for file in sorted((Path(__file__).parent.parent / "podpis" / "vzory").rglob("*"))
                    if file.suffix in (".json", ".txt"))
    if any(value in trial for value in values):
        fail(f"{path.name} holds a key of the tests")
    digits = hashlib.sha256(data).hexdigest()[:32]
    print("::notice title=public keys of the releases::fingerprint " + " ".join(digits[i:i + 4] for i in range(0, 32, 4)))


if __name__ == "__main__":
    if sys.argv[1:2] == ["keys"] and len(sys.argv) == 3:
        keys(Path(sys.argv[2]))
    elif len(sys.argv) == 4:
        make(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
