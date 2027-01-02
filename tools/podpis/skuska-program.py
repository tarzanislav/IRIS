"""The whole life of the keys with the program iris-podpis (tools/podpis/program), in folders in place of the sticks and
with trial keys made for this run:

  python3 -I skuska-program.py PROGRAM [--bat] [--vystup DIR]
  python3 -I skuska-program.py --over DIR

PROGRAM is the built iris-podpis; --bat starts it by the owner's .bat files (Windows). Every signature it makes is then
checked by a program that shares no code with it: podpis.verify, which is OpenSSL 3.5 or newer. Where that is missing
(Windows), --vystup keeps the signatures, and --over checks them elsewhere."""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
specification = importlib.util.spec_from_file_location("skuska", HERE / "skuska.py")
skuska = importlib.util.module_from_spec(specification)
specification.loader.exec_module(skuska)
podpis, check, manifest, PASSWORD = skuska.podpis, skuska.check, skuska.manifest, skuska.PASSWORD
SCRIPTS = {"vytvorit": "KLUCE-VYTVORIT.bat", "zaloha": "KLUCE-ZALOHA.bat", "obnova": "KLUCE-OBNOVA.bat", "podpisat": "PODPISAT-VYDANIE.bat"}
MAIN, MAIN_COPY, BACKUP = "iris-hlavny-kluc.dpapi", "iris-hlavny-kluc-zaloha.txt", "iris-zalozny-kluc.txt"
RECORD, PUBLIC = podpis.RECORD, "release-keys-SKUSKA.txt"
ONCE = (PASSWORD,)


def start(command, text):
    if command[0] == "cmd":  # the form in which cmd takes any quotes inside as they are
        command = f'cmd /d /s /c "{subprocess.list2cmdline(map(str, command[1:]))}"'
        return subprocess.run(command, input=text.encode(), capture_output=True)
    return subprocess.run([str(part) for part in command], input=text.encode(), capture_output=True)


class Life:
    def __init__(self, root, program, scripts, kept):
        self.root, self.program, self.scripts, self.kept, self.signed = root, program, scripts, kept, 0

    def folder(self, name):
        """A folder KLUCE-IRIS as the owner has it: the program and the scripts inside."""
        folder = self.root / name / "KLUCE-IRIS"
        folder.mkdir(parents=True)
        shutil.copy(self.program, folder)
        for script in SCRIPTS.values():
            shutil.copy(HERE / "windows" / script, folder)
            text = (folder / script).read_bytes()
            check(text.count(b"\n") == text.count(b"\r\n") > 0, f"{script} is not in CRLF")
        return folder

    def stick(self, name):
        (self.root / name).mkdir()
        return self.root / name

    def run(self, command, folder, *arguments, usb=None, lines=(), ok=True, has=""):
        trial = ("--skuska", "--usb", usb) if usb else ()
        if self.scripts and command in SCRIPTS and (folder / SCRIPTS[command]).is_file():
            line = ["cmd", folder / SCRIPTS[command], *trial, *arguments]
        else:
            line = [self.program, command, folder, *trial, *arguments]
        result = start(line, "".join(f"{line}\n" for line in lines))
        out = result.stdout.decode("utf-8", errors="replace")
        good = (result.returncode == 0) == ok and has in out and ("CHYBA" in out) != ok and not result.stderr
        if not good:
            print(out, result.stderr.decode(errors="replace"))
        check(good, f"{command} {' '.join(map(str, arguments))}: exit {result.returncode}, expected {'success' if ok else 'failure'} and '{has}'")
        check(PASSWORD not in out, "the password was shown")
        return out

    def sign(self, folder, usb, data, *options, pair="main", version="0.7.0", **expected):
        """Signs and keeps what was signed for the check by OpenSSL."""
        (folder / podpis.MANIFEST).write_bytes(data)
        out = self.run("podpisat", folder, *options, usb=usb, lines=(version, PASSWORD), **expected)
        self.signed += 1
        name = f"{self.signed:02}.{pair}"
        (self.kept / f"{name}.json").write_bytes(data)
        shutil.copyfile(folder / podpis.SIGNATURE, self.kept / f"{name}.sig")
        return out


def content(*folders):
    return {path: path.read_bytes() for folder in folders for path in folder.rglob("*") if path.is_file()}


def names(folder):
    return sorted(path.name for path in folder.iterdir() if path.suffix not in (".bat", ".exe") and path.name != "iris-podpis")


def places(life):
    """Where the keys may not be made."""
    stick = life.stick("usb-miesta")
    for place in ("technik", "IRIS-dielna", "OneDrive", "Proton Drive", "Dropbox", "Google Drive"):
        life.run("vytvorit", life.folder(f"{place}/x"), usb=stick, lines=(PASSWORD, PASSWORD), ok=False, has=place)
    folder = life.folder("miesta")
    other = folder.parent / "INY"
    other.mkdir()
    life.run("vytvorit", other, usb=stick, lines=(PASSWORD, PASSWORD), ok=False, has="s názvom KLUCE-IRIS")
    for wrong in (folder, folder.parent, folder / "nie je"):
        life.run("vytvorit", folder, usb=wrong, lines=(PASSWORD, PASSWORD), ok=False)
    check(not names(folder) and not names(stick) and not names(other), "a refused run left files")


def making(life, folder, stick):
    out = life.run("vytvorit", folder, usb=stick, has="SKÚŠKA",
                   lines=("kratke", "aaaaaaaaaaaaaaaaaaaaaaa", "heslo s makčeňom a dosť dlhé", PASSWORD, "ine", PASSWORD, PASSWORD))
    check(names(folder) == [MAIN, RECORD, PUBLIC] and names(stick) == [BACKUP, RECORD, PUBLIC], "other files than expected")
    data = (folder / PUBLIC).read_bytes()
    public = podpis.parse_public(data)
    check(len(data) == 568 and data == (stick / PUBLIC).read_bytes(), "release-keys.txt is wrong")
    check(len({*public["main"].values(), *public["backup"].values()}) == 4, "two keys are the same")
    digits = podpis.hashlib.sha256(data).hexdigest()[:32]
    check(" ".join(digits[i:i + 4] for i in range(0, 32, 4)) in out, "the fingerprint is not shown")
    stored = (stick / BACKUP).read_text("ascii")
    form = re.fullmatch(r"format=iris-podpisove-kluce-1\npar=zalozny\nskuska=1\nsol=[0-9a-f]{64}\nkroky=([0-9]+)\nnonce=[0-9a-f]{24}\n"
                        r"odtlacok=[0-9a-f]{64}\ndata=[0-9a-f]{256}\n", stored)
    check(form and int(form[1]) >= 1_000_000, "the backup pair has another form")
    # the main pair has the same text inside the layer of the system, the backup pair is nowhere on the computer
    layer = (folder / MAIN).read_text("ascii").split("\n")[1]
    check(layer.startswith("dpapi=" if os.name == "nt" or life.scripts else "skusobna-vrstva-bez-ochrany="), "another layer on the computer")
    on_computer = b"".join(content(folder).values())
    hidden = b"par=zalozny"
    check(hidden + b"\n" not in on_computer and hidden.hex().encode() not in on_computer, "the backup pair is on the computer")
    before = content(folder, stick)
    life.run("vytvorit", folder, usb=stick, lines=(PASSWORD, PASSWORD), ok=False, has="nikdy neprepíšem")
    life.run("vytvorit", folder, usb=life.stick("usb-prazdny"), lines=(PASSWORD, PASSWORD), ok=False, has="V priečinku KLUCE-IRIS už je")
    life.run("vytvorit", life.folder("druhy"), usb=stick, lines=(PASSWORD, PASSWORD), ok=False, has="Na USB už je")
    check(before == content(folder, stick) and not names(life.root / "usb-prazdny"), "a refused run changed files")
    return public


def backing_up(life, folder, stick, copy):
    life.run("zaloha", folder, usb=stick, lines=ONCE, ok=False, has="vezmi iný USB")
    life.run("zaloha", folder, usb=copy, lines=("zle", "zle", "zle"), ok=False, has="Heslo nesedí")
    check(not names(copy), "a backup without the password")
    life.run("zaloha", folder, usb=copy, lines=("preklep", PASSWORD), has="skúšobný podpis sedí")
    check(names(copy) == [MAIN_COPY, RECORD, PUBLIC], "other files in the backup")
    check("par=hlavny\nskuska=1\n" in (copy / MAIN_COPY).read_text("ascii"), "the backup has another form")
    life.run("zaloha", folder, usb=copy, lines=ONCE, ok=False, has="nikdy neprepíšem")


def signing(life, folder, stick):
    place, signature = folder / podpis.MANIFEST, folder / podpis.SIGNATURE
    life.run("podpisat", folder, usb=stick, ok=False, has="nedá prečítať")
    for name, data in skuska.bad_manifests():
        place.write_bytes(data)
        # the owner's clock may be before the time of the example, never a thousand years
        check("Manifest sa nedá prijať" in life.run("podpisat", folder, usb=stick, lines=("0.7.0", PASSWORD), ok=False), f"a manifest with {name}")
    data = manifest()
    place.write_bytes(data)
    life.run("podpisat", folder, usb=stick, lines=("0.7.1", PASSWORD), ok=False, has="nie je potvrdená")
    life.run("podpisat", folder, usb=stick, lines=("0.7.0", "zle", "zle", "zle"), ok=False, has="Heslo nesedí")
    check(not signature.exists() and b"version=0.0.0" in (folder / RECORD).read_bytes(), "a signature without the password")
    out = life.sign(folder, stick, data)
    digest = podpis.hashlib.sha256(data).hexdigest()
    check(all(text in out for text in ("b-2.bin", "0123456789abcdef0123456789abcdef01234567", digest, "1,0 kB")), "the list for the owner is not whole")
    first = signature.read_bytes()
    check(len(first) == podpis.SIGNATURE_SIZE, "the signature has another size")
    check((folder / RECORD).read_bytes() == f"version=0.7.0\nsha256={digest}\n".encode(), "the record is wrong")
    life.sign(folder, stick, data, has="presne tento súbor")
    check((folder / (podpis.SIGNATURE + ".predosly-1")).read_bytes() == first != signature.read_bytes(), "the earlier signature was lost")
    for version, changes in (("0.7.0", {"commit": "f" * 40}), ("0.6.9", {}), ("0.0.9", {})):
        place.write_bytes(manifest(version, **changes))
        life.run("podpisat", folder, usb=stick, lines=(version, PASSWORD), ok=False, has="musí byť vyššia")
    # the backup pair has a record of its own, on its stick
    life.sign(folder, stick, data, "--zalozny", pair="backup", has="zatiaľ nič")
    check(b"version=0.7.0" in (stick / RECORD).read_bytes(), "the stick has no record")
    place.write_bytes(manifest("0.6.9"))
    life.run("podpisat", folder, "--zalozny", usb=stick, lines=("0.6.9", PASSWORD), ok=False, has="musí byť vyššia")
    # what the main pair has signed counts for the backup pair, and the other way round
    newer = manifest("0.8.0")
    life.sign(folder, stick, newer, version="0.8.0")
    for version, changes in (("0.7.5", {}), ("0.8.0", {"commit": "e" * 40})):
        place.write_bytes(manifest(version, **changes))
        life.run("podpisat", folder, "--zalozny", usb=stick, lines=(version, PASSWORD), ok=False, has="Hlavný pár už podpísal verziu 0.8.0")
    life.sign(folder, stick, newer, "--zalozny", pair="backup", version="0.8.0")
    life.sign(folder, stick, manifest("0.9.0"), "--zalozny", pair="backup", version="0.9.0")
    check((folder / RECORD).read_bytes() == (stick / RECORD).read_bytes(), "the main pair does not know of a signature of the backup pair")
    place.write_bytes(manifest("0.8.5"))
    life.run("podpisat", folder, usb=stick, lines=("0.8.5", PASSWORD), ok=False, has="musí byť vyššia")
    practice = life.root / "nacvik-manifest.json"
    practice.write_bytes(manifest("0.10.0"))
    life.run("podpisat", folder, practice, usb=stick, lines=("0.10.0", PASSWORD), has="nacvik-manifest.sig")
    place.write_bytes(manifest("0.11.0"))
    good = (folder / RECORD).read_bytes()
    for bad in (b"version=0.7.0\n", b"", None):
        (folder / RECORD).unlink()
        if bad is not None:
            (folder / RECORD).write_bytes(bad)
        life.run("podpisat", folder, usb=stick, lines=("0.11.0", PASSWORD), ok=False, has="záznam")
        life.run("podpisat", folder, "--zalozny", usb=stick, lines=("0.11.0", PASSWORD), ok=False, has="záznam")
    (folder / RECORD).write_bytes(good)
    # keys that do not belong to release-keys.txt
    keys = (folder / PUBLIC).read_bytes()
    (folder / PUBLIC).write_bytes((HERE / "vzory" / "iris" / PUBLIC).read_bytes())
    life.run("podpisat", folder, usb=stick, lines=("0.11.0", PASSWORD), ok=False, has="nepatria")
    life.run("podpisat", folder, "--zalozny", usb=stick, lines=("0.11.0", PASSWORD), ok=False, has="líšia")
    (folder / PUBLIC).write_bytes(keys)
    # a run without the mark of a trial takes no trial keys
    life.run("podpisat", folder, lines=("",) if life.scripts else (), ok=False, has="zo skúšky" if life.scripts else "len Windows")
    if life.scripts:
        for answer in ("x", '"', '"x" & echo', '""'):
            life.run("podpisat", folder, lines=(answer,), ok=False, has="len Enter")  # cmd may print its own texts in another code page
    return first


def restoring(life, folder, stick, copy):
    before = content(folder, copy)
    life.run("obnova", folder, usb=copy, has="Obnova netreba")
    check(before == content(folder, copy), "a restoration over good keys changed something")
    # a new computer: an empty folder; the owner knows of a later version than the backup
    new = life.folder("novy-pocitac")
    life.run("obnova", new, usb=stick, lines=ONCE, ok=False, has="nedá otvoriť")
    life.run("obnova", new, usb=copy, lines=("zle", "zle", "zle"), ok=False, has="Heslo nesedí")
    check(not names(new), "a failed restoration left files")
    life.run("obnova", new, usb=copy, lines=(PASSWORD, "nieco", "0.9.0"), has="skúšobný podpis sedí")
    check(names(new) == [MAIN, RECORD, PUBLIC], "other files after the restoration")
    (new / podpis.MANIFEST).write_bytes(manifest("0.9.0"))
    life.run("podpisat", new, usb=stick, lines=("0.9.0", PASSWORD), ok=False, has="musí byť vyššia")
    life.sign(new, stick, manifest("0.9.1"), version="0.9.1")
    # a file that this system does not open is put aside, nothing is lost
    text = bytearray((new / MAIN).read_bytes())
    text[-2] ^= 1
    (new / MAIN).write_bytes(text)
    life.run("podpisat", new, usb=stick, lines=("0.9.1", PASSWORD), ok=False, has="KLUCE-OBNOVA.bat")
    life.run("obnova", new, usb=copy, lines=ONCE, has="iris-hlavny-kluc.dpapi.neotvoritelny-1")
    check((new / (MAIN + ".neotvoritelny-1")).read_bytes() == text, "the unreadable file was changed")
    life.sign(new, stick, manifest("0.9.1"), version="0.9.1", has="presne tento súbor")
    # only the record is lost
    (new / RECORD).write_bytes(b"x")
    life.run("obnova", new, usb=copy, lines=(PASSWORD, "0.9.1"), has="obnovený")
    check((new / (RECORD + ".poskodeny-1")).read_bytes() == b"x" and b"version=0.9.1" in (new / RECORD).read_bytes(), "the record is not restored")
    # the keys of somebody else are not replaced
    other, other_stick = life.folder("cudzi"), life.stick("usb-cudzi")
    life.run("vytvorit", other, usb=other_stick, lines=(PASSWORD, PASSWORD))
    (other / RECORD).unlink()
    before = content(other)
    life.run("obnova", other, usb=copy, lines=(PASSWORD, ""), ok=False, has="iný hlavný kľúč")
    (other / MAIN).unlink()
    life.run("obnova", other, usb=copy, lines=(PASSWORD, ""), ok=False, has="iné verejné kľúče")
    check({path: data for path, data in before.items() if path.name != MAIN} == content(other), "keys of another pair were changed")


def checking(life, folder, first):
    release, data, keys = life.root / "vydanie", manifest(), ("--kluce", folder / PUBLIC)
    release.mkdir()
    for name, text in (("a.txt", b"prvy"), ("b-2.bin", b"\0" * 1000), (podpis.MANIFEST, data), (podpis.SIGNATURE, first)):
        (release / name).write_bytes(text)
    life.run("overit", release, *keys, has="VŠETKO SEDÍ: súborov 2.")
    life.run("overit", release, "--kluce", HERE / "vzory" / "iris" / PUBLIC, ok=False, has="PODPIS NEPLATÍ")
    life.run("overit", release, "--kluce", HERE.parent / "lab" / "release-keys.txt", ok=False)
    life.run("odtlacok", folder / PUBLIC, has="Odtlačok")
    second = next(path for path in life.kept.glob("*.backup.sig") if path.with_suffix(".json").read_bytes() == data).read_bytes()
    (release / podpis.SIGNATURE).write_bytes(second)
    life.run("overit", release, *keys, has="záložný pár")
    a, b = first.split(b"\n"), second.split(b"\n")
    for bad in (*skuska.bad_signatures(first), b"\n".join((a[0], a[1], b[2], b"")), b"\n".join((a[0], b[1], a[2], b""))):
        (release / podpis.SIGNATURE).write_bytes(bad)
        life.run("overit", release, *keys, ok=False)
    (release / podpis.SIGNATURE).write_bytes(first)
    (release / "a.txt").write_bytes(b"prvz")
    life.run("overit", release, *keys, ok=False, has="ZMENENÝ    a.txt")
    (release / "a.txt").unlink()
    life.run("overit", release, *keys, ok=False, has="chýba      a.txt")
    life.run("overit", release, *keys, "--len-stiahnute", has="VŠETKO SEDÍ: súborov 1.")
    (release / "a.txt").write_bytes(b"prvy")
    (release / "navyse.exe").write_bytes(b"")
    life.run("overit", release, *keys, ok=False, has="NEPODPÍSANÝ navyse.exe")
    life.run("overit", release, *keys, "--len-stiahnute", ok=False, has="NEPODPÍSANÝ navyse.exe")
    (release / "navyse.exe").unlink()
    (release / podpis.MANIFEST).write_bytes(data + b" ")
    life.run("overit", release, *keys, ok=False, has="PODPIS NEPLATÍ")


def whole(root, program, scripts, kept):
    life = Life(root, program, scripts, kept)
    places(life)
    folder, stick, copy = life.folder("pocitac"), life.stick("usb-zalozny"), life.stick("usb-zaloha")
    making(life, folder, stick)
    backing_up(life, folder, stick, copy)
    first = signing(life, folder, stick)
    checking(life, folder, first)
    restoring(life, folder, stick, copy)
    for path, data in content(root).items():
        check(PASSWORD.encode() not in data, f"the password is in {path.name}")
    shutil.copyfile(folder / PUBLIC, kept / PUBLIC)


def independent(kept):
    """Every kept signature by OpenSSL: holds for its pair, not for the other one or for halves of both."""
    print(podpis.check_openssl())
    public = podpis.parse_public((kept / PUBLIC).read_bytes())
    signatures = sorted(kept.glob("*.sig"))
    check(len(signatures) >= 5, "signatures are missing")
    for path in signatures:
        data, signature, pair = path.with_suffix(".json").read_bytes(), path.read_bytes(), path.name.split(".")[1]
        other = public["backup" if pair == "main" else "main"]
        check(podpis.verify(podpis.CONTEXT, data, signature, **public[pair]), f"OpenSSL refuses {path.name}")
        check(not podpis.verify(podpis.CONTEXT, data, signature, **other), f"{path.name} holds for the other pair")
        check(not podpis.verify(podpis.CONTEXT, data, signature, public[pair]["p384"], other["slhdsa"]), f"{path.name} holds for a mixed pair")
        check(not podpis.verify(podpis.TRIAL_CONTEXT, data, signature, **public[pair]), f"{path.name} holds for another purpose")
        check(json.loads(data)["product"] == "iris-network", "another message")


def main():
    for stream in (sys.stdout, sys.stderr):  # the console of Windows in CI is not in UTF-8
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("program", nargs="?", type=Path)
    parser.add_argument("--bat", action="store_true")
    parser.add_argument("--vystup", type=Path)
    parser.add_argument("--over", type=Path)
    options = parser.parse_args()
    if options.over:
        independent(options.over)
    else:
        with tempfile.TemporaryDirectory() as temporary:
            kept = options.vystup or Path(temporary) / "podpisy"
            kept.mkdir(parents=True)
            (Path(temporary) / "zivot").mkdir()
            whole(Path(temporary).resolve() / "zivot", options.program.resolve(), options.bat, kept)
            if not options.vystup:
                independent(kept)
    print(f"::notice title=podpis::{skuska.count} checks passed")


if __name__ == "__main__":
    main()
