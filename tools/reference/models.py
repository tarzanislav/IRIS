"""The table of translation models (models.json) for the scripts of CI and the release – Python standard library only.

  check [--release ID...]         the table is sound; with --release the given packs must be pinned and have a file
  field ID NAME                   one field of a model (empty when null): pair, repo, revision, target_token, file, family
  ids [--packs]                   the ids of the table (with --packs only those with a release file)
  header FILE.iris                the header of an IRIS model file (config, provenance) as JSON
  catalog FOLDER ID...            the catalog packs.json of a release for the int8 files of the given packs in FOLDER
                                  (OCR_FILE and OCR_SOURCE in the environment add the OCR model)
  notice FOLDER ID...             the part of NOTICE.txt about the language packs: model, revision, licence, authors,
                                  the works to cite and what was changed (CC BY 4.0 asks for all of it)
"""
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path

TABLE = Path(__file__).resolve().parent / "models.json"
LICENCES = {  # licence of the model card → SPDX identifier, name and text
    "apache-2.0": ("Apache-2.0", "Apache License 2.0", "https://www.apache.org/licenses/LICENSE-2.0"),
    "cc-by-4.0": ("CC-BY-4.0", "Creative Commons Attribution 4.0 International", "https://creativecommons.org/licenses/by/4.0/"),
    "mit": ("MIT", "MIT License", "https://opensource.org/license/mit"),
}
FIELDS = ("pair", "repo", "revision", "target_token", "file", "family")


def table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8"))


def model(data: dict, model_id: str) -> dict:
    try:
        return data["models"][model_id]
    except KeyError:
        raise SystemExit(f"models.json: no model {model_id!r} (known: {', '.join(data['models'])})")


def check(data: dict, release: list) -> list:
    problems = []
    files = {}
    for model_id, m in data["models"].items():
        missing = [f for f in FIELDS if f not in m]
        if missing:
            problems.append(f"{model_id}: fields {missing} are missing")
            continue
        pair = m["pair"]
        if not re.fullmatch(r"[a-z]{2}-[a-z]{2}", pair or ""):
            problems.append(f"{model_id}: pair {pair!r} is not like en-sk")
        if not re.fullmatch(r"[0-9a-f]{40}", m["revision"] or "") and m["revision"] != "main":
            problems.append(f"{model_id}: revision {m['revision']!r} is neither a 40-hex commit nor main")
        if m["target_token"] is not None and not re.fullmatch(r">>[a-z_]{2,8}<<", m["target_token"]):
            problems.append(f"{model_id}: target token {m['target_token']!r} is not like >>ces<<")
        if m["family"] not in data["families"]:
            problems.append(f"{model_id}: family {m['family']!r} is not in families")
        if m["file"] is not None:
            if not m["file"].endswith(f"-{pair}-int8.iris") or "/" in m["file"]:
                problems.append(f"{model_id}: file {m['file']!r} must end in -{pair}-int8.iris (how IRIS recognises the direction)")
            if m["file"] in files:
                problems.append(f"{model_id}: file {m['file']} is also the file of {files[m['file']]}")
            files[m["file"]] = model_id
    pairs = {}
    for model_id in release:
        m = model(data, model_id)
        if not re.fullmatch(r"[0-9a-f]{40}", m["revision"]):
            problems.append(f"{model_id}: a released pack needs a pinned revision, not {m['revision']!r}")
        if m["file"] is None:
            problems.append(f"{model_id}: a helper model (file null) is not a pack")
        if m["pair"] in pairs:
            problems.append(f"{model_id}: the release has two packs of {m['pair']} ({pairs[m['pair']]}, {model_id})")
        pairs[m["pair"]] = model_id
    return problems


def header(path: Path) -> dict:
    with open(path, "rb") as f:
        if f.read(8) != b"IRISMDL1":
            raise SystemExit(f"{path}: not an IRIS model file")
        (length,) = struct.unpack("<q", f.read(8))
        return json.loads(f.read(length).decode("utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def released(data: dict, folder: Path, model_id: str) -> tuple:
    """The model of a pack, its file in the folder and the provenance recorded inside the file (checked against the table)."""
    m = model(data, model_id)
    if m["file"] is None:
        raise SystemExit(f"{model_id}: a helper model is not a pack")
    path = folder / m["file"]
    if not path.is_file():
        raise SystemExit(f"{m['file']} is missing in {folder}")
    provenance = header(path)["provenance"]
    if provenance.get("repo") != m["repo"] or provenance.get("revision") != m["revision"]:
        raise SystemExit(f"{m['file']}: made from {provenance.get('repo')}@{provenance.get('revision')}, the table says "
                         f"{m['repo']}@{m['revision']}")
    licence = str(provenance.get("license", "")).lower()
    if licence not in LICENCES:
        raise SystemExit(f"{m['file']}: licence {licence!r} is not allowed")
    return m, path, provenance, licence


def catalog(data: dict, folder: Path, ids: list) -> dict:
    problems = check(data, ids)
    if problems:
        raise SystemExit("models.json: " + "; ".join(problems))
    packs = []
    for model_id in ids:
        m, path, provenance, licence = released(data, folder, model_id)
        family = data["families"][m["family"]]
        spdx, _, url = LICENCES[licence]
        packs.append({
            "pair": m["pair"], "file": m["file"], "size": path.stat().st_size, "sha256": sha256(path),
            "license": spdx, "license_url": url, "source": f"{m['repo']}@{m['revision']}",
            "authors": family["authors"],
            "attribution": f"{family['name']} model {m['repo']} by {family['authors']}, licence {spdx} ({url}); "
                           f"converted to the IRIS format and quantized to int8",
        })
    result = {"format": 1, "packs": packs}
    ocr_file = os.environ.get("OCR_FILE")
    if ocr_file:
        path = folder / ocr_file
        if not path.is_file():
            raise SystemExit(f"{ocr_file} is missing in {folder}")
        result["ocr"] = {"file": ocr_file, "size": path.stat().st_size, "sha256": sha256(path),
                         "source": os.environ.get("OCR_SOURCE") or "IRIS OCR"}
    return result


def notice(data: dict, folder: Path, ids: list) -> str:
    lines = ["Language packs: the int8 model files below are translation models of other authors, converted to the IRIS",
             "format (own tensor names; weights unchanged) by tools/reference/marian_reference.py and quantized to int8",
             "(one scale per row) by iris quantize – changes of the original models. The models are given as they are,",
             "without warranties of any kind, as their licences say; their authors do not endorse IRIS.", ""]
    for model_id in ids:
        m, path, provenance, licence = released(data, folder, model_id)
        family = data["families"][m["family"]]
        spdx, name, url = LICENCES[licence]
        src, tgt = m["pair"].split("-")
        lines.append(f"{m['file']} ({src} → {tgt})")
        lines.append(f"  Model:    {family['name']} {m['repo']}, revision {m['revision']}")
        lines.append(f"            https://huggingface.co/{m['repo']}/tree/{m['revision']}")
        lines.append(f"  Authors:  {family['authors']}")
        lines.append(f"  Licence:  {name} ({spdx}), {url}")
        if m["target_token"]:
            lines.append(f"  Use:      a multilingual model; IRIS puts the target-language label {m['target_token']} before every sentence")
        lines.append("  Please cite:")
        lines.extend(f"    {c}" for c in family["cite"])
        lines.append(f"  SHA-256 of the file: {sha256(path)}")
        lines.append("")
    lines.append("Quality of the packs was measured on FLORES-200 devtest (CC BY-SA 4.0, NLLB Team, Meta) – only measured")
    lines.append("with in CI; it is neither part of this release nor learned from.")
    return "\n".join(lines)


def main() -> None:
    args = sys.argv[1:]
    data = table()
    if args[:1] == ["check"]:
        release = args[2:] if args[1:2] == ["--release"] else []
        problems = check(data, release)
        for p in problems:
            print(f"::error title=models.json::{p}")
        sys.exit(1 if problems else 0)
    elif args[:1] == ["field"] and len(args) == 3:
        if args[2] not in FIELDS:
            raise SystemExit(f"no field {args[2]!r} ({', '.join(FIELDS)})")
        value = model(data, args[1])[args[2]]
        print("" if value is None else value)
    elif args[:1] == ["ids"]:
        print(" ".join(k for k, m in data["models"].items() if args[1:] != ["--packs"] or m["file"]))
    elif args[:1] == ["header"] and len(args) == 2:
        h = header(Path(args[1]))
        print(json.dumps({"kind": h.get("kind"), "config": h.get("config"), "provenance": h.get("provenance")}, ensure_ascii=False))
    elif args[:1] == ["catalog"] and len(args) >= 3:
        print(json.dumps(catalog(data, Path(args[1]), args[2:]), ensure_ascii=False, indent=2))
    elif args[:1] == ["notice"] and len(args) >= 3:
        print(notice(data, Path(args[1]), args[2:]))
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
