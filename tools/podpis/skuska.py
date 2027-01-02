"""The tests of the signing tools (tools/podpis), in CI on Debian 13 without a network:

  python3 -I tools/podpis/skuska.py            everything in folders, with keys made for this run
  python3 -I tools/podpis/skuska.py --usb DIR  the same scripts as the owner runs them, with real labelled file systems:
                                               DIR holds the images prenos.img, 1.img, 2.img, 3.img as loop devices
  python3 -I tools/podpis/skuska.py --vzor DIR writes a signed example for the tests in C# (the secret keys are lost)"""
import base64
import datetime
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
specification = importlib.util.spec_from_file_location("podpis", HERE / "podpis.py")
podpis = importlib.util.module_from_spec(specification)
specification.loader.exec_module(podpis)
PASSWORD = "bado kelu nimo tefa rusi pova"
count = 0


def check(condition, what):
    global count
    count += 1
    if not condition:
        print(f"::error title=podpis::{what}")
        raise SystemExit(1)


def run(script, *arguments, lines=(), ok=True, has=""):
    result = subprocess.run(["bash", str(HERE / script), *map(str, arguments)], input="".join(f"{line}\n" for line in lines),
                            capture_output=True, text=True)
    good = (result.returncode == 0) == ok and has in result.stdout and "Traceback" not in result.stderr
    if not good:
        print(result.stdout, result.stderr)
    check(good, f"{script} {' '.join(map(str, arguments))}: exit {result.returncode}, expected {'success' if ok else 'failure'} and '{has}'")
    check(PASSWORD not in result.stdout + result.stderr, "the password was shown")
    return result.stdout


def manifest(version="0.7.0", files=None, **changes):
    value = {"format": 2, "product": "iris-network", "version": version, "commit": "0123456789abcdef0123456789abcdef01234567",
             "created": "2027-01-01T10:00:00Z",
             "files": [{"name": name, "size": len(data), "sha256": podpis.hashlib.sha256(data).hexdigest()}
                       for name, data in sorted((files or {"a.txt": b"prvy", "b-2.bin": b"\0" * 1000}).items())]}
    value.update(changes)
    return (json.dumps(value, indent=1) + "\n").encode()


def refused(action, *arguments):
    try:
        action(*arguments)
    except podpis.Problem:
        return True
    return False


def patterns():
    """The patterns of ORCHIDEA: one signed by its own code, one by an independent OpenSSL."""
    one, two = (json.loads((HERE / "vzory" / name).read_text("utf-8")) for name in ("orchidea.json", "openssl.json"))
    for v in (one, two):
        message, signature, keys = bytes.fromhex(v["sprava_hex"]), v["podpis"].encode(), (v["p384"], v["slhdsa"])
        check(podpis.verify(v["kontext"], message, signature, *keys), f"pattern {v['povod']} does not hold")
        check(not podpis.verify(podpis.CONTEXT, message, signature, *keys), "another context holds")
        check(not podpis.verify(v["kontext"], message + b"\0", signature, *keys), "a longer message holds")
        check(not podpis.verify(v["kontext"], message, signature, "", keys[1]), "an empty P-384 key holds")
        check(not podpis.verify(v["kontext"], message, signature, keys[0], ""), "an empty SLH-DSA key holds")
        other = two if v is one else one
        check(not podpis.verify(v["kontext"], message, signature, v["p384"], other["slhdsa"]), "a mixed pair of keys holds")
        check(not podpis.verify(v["kontext"], message, signature, other["p384"], v["slhdsa"]), "a mixed pair of keys holds")
        forms(v["kontext"], message, signature, keys)


def bad_signatures(signature):
    """Other spellings of a good signature, and changed bits in all its parts."""
    lines = signature.split(b"\n")
    bad = [b"", signature[:-1], signature + b"\n", signature.replace(b"\n", b"\r\n"), b"\xef\xbb\xbf" + signature,
           b"\n".join((lines[0], lines[2], lines[1], b"")), b"\n".join((lines[0], lines[1].upper(), lines[2], b"")),
           b"\n".join((lines[0], lines[1], lines[1], b"")), signature.replace(b"p384=", b"p384 ="), b"# x\n" + signature,
           signature.replace(b"alg=ecdsa-p384-sha384+", b"alg=")]
    raw, slh = podpis.parse_signature(signature)
    for place in (0, 47, 48, 95):  # a changed bit in r and in s
        changed = bytearray(raw)
        changed[place] ^= 1
        bad.append(signature.replace(raw.hex().encode(), bytes(changed).hex().encode()))
    for place in (0, 16, 4000, 7855):  # a changed bit in the randomizer, the trees and the end
        changed = bytearray(slh)
        changed[place] ^= 0x80
        bad.append(signature.replace(base64.b64encode(slh), base64.b64encode(bytes(changed))))
    bad.append(signature.replace(raw.hex().encode(), b"0" * 192))
    # base64 whose unused bits are not zero is another spelling of the same bytes
    last = signature[-3:-2]
    alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    bad.append(signature[:-3] + alphabet[alphabet.index(last) ^ 1:][:1] + signature[-2:])
    return bad


def forms(context, message, signature, keys):
    for i, text in enumerate(bad_signatures(signature)):
        check(text != signature and not podpis.verify(context, message, text, *keys), f"a wrong form {i} of the signature holds")


def bad_manifests():
    file = {"name": "a", "size": 1, "sha256": "0" * 64}
    for name, data in {
            "a BOM": b"\xef\xbb\xbf" + manifest(), "no JSON": b"{", "a list": b"[]", "format 1": manifest(format=1), "format 2.0": manifest(format=2.0),
            "true": manifest(format=True), "another product": manifest(product="iris"), "one more item": manifest(extra=1),
            "version": manifest("0.7"), "version 00": manifest("0.07.0"), "version with a line": manifest("0.7.0\n"),
            "version as a number": manifest(7), "commit": manifest(commit="abc"), "the future": manifest(created="2999-01-02T01:00:00Z"),
            "no such day": manifest(created="2026-02-30T00:00:00Z"), "a zone": manifest(created="2026-02-20T00:00:00+01:00"),
            "no files": manifest(files={"a": b""}, **{}).replace(b'"files": [', b'"files": [], "x": ['),
            "twice": manifest().replace(b'"format": 2', b'"format": 2, "format": 2'), "not ASCII": manifest(product="íris").decode("unicode_escape").encode()}.items():
        yield name, data
    for name, files in {"a path": [{**file, "name": "../a"}], "a slash": [{**file, "name": "a/b"}], "a dot": [{**file, "name": ".a"}],
                        "order": [{**file, "name": "b"}, file], "the same twice": [file, file], "case": [{**file, "name": "A"}, file],
                        "itself": [{**file, "name": podpis.MANIFEST}], "a negative size": [{**file, "size": -1}], "a size as text": [{**file, "size": "1"}],
                        "big letters": [{**file, "sha256": "A" * 64}], "more": [{**file, "x": 1}], "text": ["a"], "none": []}.items():
        value = json.loads(manifest())
        value["files"] = files
        yield f"{name} in its files", json.dumps(value).encode()


def manifests():
    now = datetime.datetime(2027, 1, 2, tzinfo=datetime.timezone.utc)
    check(podpis.parse_manifest(manifest(), now)["version"] == "0.7.0", "a good manifest is refused")
    check(refused(podpis.parse_manifest, manifest(created="2027-01-02T01:00:00Z"), now), "a manifest from the next hour is taken")
    for name, data in bad_manifests():
        check(refused(podpis.parse_manifest, data, now), f"a manifest with {name} is taken")


def signatures_der():
    for r, s in ((1, 1), (2**383, 2**384 - 1), (2**200, 2**375 + 5), (0, 127), (128, 255)):
        raw = r.to_bytes(48, "big") + s.to_bytes(48, "big")
        check(podpis.raw_signature(podpis.der_signature(raw)) == raw, "DER there and back differs")
    for bad in (b"", b"\x30", b"\x30\x06\x02\x01\x01\x02\x01", b"\x31\x06\x02\x01\x01\x02\x01\x01", b"\x30\x07\x02\x01\x01\x02\x01\x01\x00"):
        check(refused(podpis.raw_signature, bad), "a wrong DER is taken")


def sticks(root):
    for label in (podpis.TRANSFER, podpis.MAIN, podpis.BACKUP, podpis.COPY):
        (root / label).mkdir(parents=True)
    return root, root / podpis.TRANSFER


def whole(root):
    """The three scripts as the owner uses them, in folders in place of the sticks."""
    trial = ("--skuska", "--priecinky", root)
    root, transfer = sticks(root)
    # a wrong first password is asked again; too short, too simple, not ASCII
    run("kluce-vytvorit.sh", *trial, lines=("kratke", "aaaaaaaaaaaaaaaaaaaaaaa", "heslo s makčeňom a dosť dlhé", PASSWORD, "ine", PASSWORD, PASSWORD), has="HOTOVO")
    public_file = transfer / "release-keys-SKUSKA.txt"
    public = podpis.parse_public(public_file.read_bytes())
    check(public_file.stat().st_size == 568 and len({*public["main"].values(), *public["backup"].values()}) == 4, "release-keys.txt is wrong")
    for label, names in ((podpis.MAIN, ["hlavny"]), (podpis.BACKUP, ["zalozny"]), (podpis.COPY, ["hlavny", "zalozny"])):
        keys = sorted((root / label).glob("*.pem"))
        check([key.name for key in keys] == [f"iris-{name}-{kind}.pem" for name in names for kind in ("p384", "slhdsa")], f"{label} has other keys")
        check(all((root / label / name).read_bytes() == (HERE / name).read_bytes() for name in ("podpis.py", "podpisat.sh")), f"{label} has no program")
        for key in keys:
            text = key.read_text()
            check(text.startswith("-----BEGIN ENCRYPTED PRIVATE KEY-----\n") and text.count("BEGIN") == 1, f"{key.name} is not encrypted")
            form = podpis.openssl(["asn1parse", "-in", str(key)]).stdout
            check(b":scrypt" in form and b":aes-256-cbc" in form and b":4000" in form, f"{key.name} has a weaker protection")
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    run("kluce-vytvorit.sh", *trial, lines=(PASSWORD, PASSWORD), ok=False, has="nikdy neprepíšem")
    public_file.rename(root / "odlozene.txt")
    run("kluce-vytvorit.sh", *trial, lines=(PASSWORD, PASSWORD), ok=False, has="nikdy neprepíšem")
    (root / "odlozene.txt").rename(public_file)
    check(before == {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}, "a second run changed the keys")

    place, signature = transfer / podpis.MANIFEST, transfer / podpis.SIGNATURE
    run("podpisat.sh", *trial, ok=False, has="nie je súbor")
    data = manifest()
    place.write_bytes(data)
    run("podpisat.sh", *trial, lines=("0.7.1", PASSWORD), ok=False, has="nie je potvrdená")
    run("podpisat.sh", *trial, lines=("0.7.0", "zle", "zle", "zle"), ok=False, has="heslo nesedí")
    check(not signature.exists(), "a signature without the password")
    out = run("podpisat.sh", *trial, lines=("0.7.0", "preklep", PASSWORD), has="HOTOVO")
    check("b-2.bin" in out and "0123456789abcdef0123456789abcdef01234567" in out, "the list for the owner is not whole")
    first = signature.read_bytes()
    check(len(first) == 10722 and podpis.verify(podpis.CONTEXT, data, first, **public["main"]), "the signature does not hold")
    check(not podpis.verify(podpis.CONTEXT, data, first, **public["backup"]), "the backup pair holds for the main one")
    check(not podpis.verify(podpis.CONTEXT, data, first, public["main"]["p384"], public["backup"]["slhdsa"]), "a mixed pair holds")
    forms(podpis.CONTEXT, data, first, tuple(public["main"].values()))
    # the same file again is allowed and keeps the earlier signature; the same version with another content, or a lower one, is not
    run("podpisat.sh", *trial, lines=("0.7.0", PASSWORD), has="presne tento súbor")
    check((transfer / (podpis.SIGNATURE + ".predosly-1")).read_bytes() == first, "the earlier signature was lost")
    for version, changes in (("0.7.0", {"commit": "f" * 40}), ("0.6.9", {}), ("0.0.9", {})):
        place.write_bytes(manifest(version, **changes))
        run("podpisat.sh", *trial, lines=(version, PASSWORD), ok=False, has="musí byť vyššia")
    place.write_bytes(data)
    run("podpisat.sh", *trial, "--zalozny", lines=("0.7.0", PASSWORD), has="HOTOVO")
    second = signature.read_bytes()
    check(podpis.verify(podpis.CONTEXT, data, second, **public["backup"]), "the signature of the backup pair does not hold")
    a, b = first.split(b"\n"), second.split(b"\n")
    check(not any(podpis.verify(podpis.CONTEXT, data, b"\n".join(mixed), **public[pair])
                  for mixed in ((a[0], a[1], b[2], b""), (a[0], b[1], a[2], b"")) for pair in public), "halves of two pairs hold together")
    for options in (("--kopia",), ("--kopia", "--zalozny")):
        run("podpisat.sh", *trial, *options, lines=("0.7.0", PASSWORD), has="HOTOVO")
    place.write_bytes(manifest(created="2999-01-01T00:00:00Z"))
    run("podpisat.sh", *trial, lines=("0.7.0", PASSWORD), ok=False, has="v budúcnosti")
    shutil.copy(HERE / "nacvik-manifest.json", transfer)
    run("podpisat.sh", *trial, "--zalozny", "--manifest", "nacvik-manifest.json", lines=("0.0.1", PASSWORD), ok=False, has="musí byť vyššia")
    record = root / podpis.MAIN / podpis.RECORD
    record.write_text("version=0.7.0\n")
    place.write_bytes(manifest("0.8.0"))
    run("podpisat.sh", *trial, lines=("0.8.0", PASSWORD), ok=False, has="poškodený záznam")

    # a downloaded release
    release = root / "vydanie"
    release.mkdir()
    for name, content in (("a.txt", b"prvy"), ("b-2.bin", b"\0" * 1000), (podpis.MANIFEST, data), (podpis.SIGNATURE, first)):
        (release / name).write_bytes(content)
    keys = ("--kluce", public_file)
    run("overit.sh", release, *keys, has="VŠETKO SEDÍ: 2")
    check(podpis.fingerprint(public_file.read_bytes()) in run("overit.sh", "--odtlacok", *keys), "no fingerprint")
    (release / podpis.SIGNATURE).write_bytes(second)
    run("overit.sh", release, *keys, has="záložný pár")
    (release / "a.txt").write_bytes(b"prvz")
    run("overit.sh", release, *keys, ok=False, has="ZMENENÝ   a.txt")
    (release / "a.txt").unlink()
    run("overit.sh", release, *keys, ok=False, has="chýba     a.txt")
    run("overit.sh", release, *keys, "--len-stiahnute", has="nestiahnutých 1")
    (release / "navyse.exe").write_bytes(b"")
    run("overit.sh", release, *keys, "--len-stiahnute", ok=False, has="NEPODPÍSANÝ navyse.exe")
    (release / podpis.MANIFEST).write_bytes(data + b" ")
    run("overit.sh", release, *keys, ok=False, has="PODPIS NEPLATÍ")
    empty = root / "prazdne.txt"
    empty.write_text("p384-main=\nslhdsa-main=\np384-backup=\nslhdsa-backup=\n")
    run("overit.sh", release, "--kluce", empty, ok=False, has="nemá správny tvar")


def usb():
    """As the owner runs it: no options, labelled file systems that are mounted one after another, no network."""
    mount = Path("/mnt")

    def owner(label, script, *arguments, lines):
        """The command of the guide: the stick mounted by hand, the script started from it."""
        subprocess.run(["mount", podpis.Sticks(None).find(label)["path"], mount], check=True)
        result = subprocess.run(["bash", str(mount / script), *arguments], input="\n".join(lines) + "\n", capture_output=True, text=True)
        print(result.stdout, result.stderr)
        check(result.returncode == 0 and "HOTOVO" in result.stdout, f"{script} on the sticks")
        check(not any(line.split()[1] == "/mnt" or line.split()[1].startswith("/run/iris-podpis") for line in Path("/proc/mounts").read_text().splitlines()),
              "a stick stayed mounted")

    subprocess.run(["mount", podpis.Sticks(None).find(podpis.TRANSFER)["path"], mount], check=True)
    for name in ("podpis.py", "kluce-vytvorit.sh", "podpisat.sh", "nacvik-manifest.json"):
        shutil.copy(HERE / name, mount)
    subprocess.run(["umount", mount], check=True)
    owner(podpis.TRANSFER, "kluce-vytvorit.sh", lines=(PASSWORD, PASSWORD))
    owner(podpis.MAIN, "podpisat.sh", "--manifest", "nacvik-manifest.json", lines=("0.0.1", PASSWORD))
    owner(podpis.BACKUP, "podpisat.sh", "--zalozny", "--manifest", "nacvik-manifest.json", lines=("0.0.1", PASSWORD))
    owner(podpis.COPY, "podpisat.sh", "--kopia", "--manifest", "nacvik-manifest.json", lines=("0.0.1", PASSWORD))


def example(folder):
    """release-keys.txt, a manifest and its signature by both pairs, for the tests in C#."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        root, transfer = sticks(Path(temporary))
        trial = ("--skuska", "--priecinky", root)
        run("kluce-vytvorit.sh", *trial, lines=(PASSWORD, PASSWORD), has="HOTOVO")
        (transfer / podpis.MANIFEST).write_bytes(manifest())
        for name, option in (("main", ()), ("backup", ("--zalozny",))):
            run("podpisat.sh", *trial, *option, lines=("0.7.0", PASSWORD), has="HOTOVO")
            shutil.copyfile(transfer / podpis.SIGNATURE, folder / f"manifest.{name}.sig")
        shutil.copyfile(transfer / "release-keys-SKUSKA.txt", folder / "release-keys-SKUSKA.txt")
        (folder / "manifest.json").write_bytes(manifest())


def main():
    print(podpis.check_openssl())
    if sys.argv[1:2] == ["--usb"]:
        usb()
    elif sys.argv[1:2] == ["--vzor"]:
        example(Path(sys.argv[2]))
    else:
        patterns()
        signatures_der()
        manifests()
        stored = HERE / "vzory" / "iris"
        public = podpis.parse_public((stored / "release-keys-SKUSKA.txt").read_bytes())
        for pair in public:
            check(podpis.verify(podpis.CONTEXT, (stored / "manifest.json").read_bytes(), (stored / f"manifest.{pair}.sig").read_bytes(), **public[pair]),
                  f"the stored example ({pair}) does not hold")
        with tempfile.TemporaryDirectory() as temporary:
            whole(Path(temporary))
    print(f"::notice title=podpis::{count} checks passed")


if __name__ == "__main__":
    os.environ.pop("PYTHONPATH", None)
    main()
