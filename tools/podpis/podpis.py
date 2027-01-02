"""The signing tools of the owner of IRIS: makes the two pairs of keys of the releases, signs the manifest of a release
and checks a signature. Python 3 with its standard library and the program openssl 3.5 or newer, nothing else.
Called by kluce-vytvorit.sh, podpisat.sh and overit.sh.

The format of the signature (two signatures over the same bytes, both must hold) is docs/dvojpodpis.md of the public
repository tarzanislav/orchidea:
  B = context || 0x0A || the exact bytes of the manifest
  ECDSA P-384 over SHA-384(B), written r || s; SLH-DSA-SHA2-128s (pure) over B with the same context
Secret keys never touch a disk unencrypted and never stand on a command line: openssl gets the password through
a pipe of its own, and the keys go from one openssl to the other through memory."""
import argparse
import base64
import datetime
import getpass
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

CONTEXT = "IRIS vydanie siete v1"
TRIAL_CONTEXT = "IRIS skuska kluca v1"  # the trial signature of a new key is worth nothing for a release
ALGORITHMS = "ecdsa-p384-sha384+slh-dsa-sha2-128s"
SIGNATURE_SIZE = 10722
MANIFEST, SIGNATURE, PUBLIC = "iris-network-manifest.json", "iris-network-manifest.sig", "release-keys.txt"
RECORD = "posledny-podpis.txt"
TRANSFER, MAIN, BACKUP, COPY = "IRIS-PRENOS", "IRIS-1", "IRIS-2", "IRIS-3"
PAIRS = {"main": "hlavný", "backup": "záložný"}
# SubjectPublicKeyInfo in front of the raw key: id-ecPublicKey with secp384r1, and id-slh-dsa-sha2-128s
SPKI_P384 = bytes.fromhex("3076301006072a8648ce3d020106052b81040022036200")
SPKI_SLHDSA = bytes.fromhex("3030300b0609608648016503040314032100")
# the most memory openssl allows (16 MB); the cost is raised by p
SCRYPT = ["-scrypt", "-scrypt_N", "16384", "-scrypt_r", "8", "-scrypt_p", "16"]
VERSION = re.compile(r"(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
OPENSSL = os.environ.get("OPENSSL") or "openssl"


class Problem(Exception):
    """Something the owner must know; the text is Slovak and says what to do."""


def say(text=""):
    print(text, flush=True)


# ---- openssl ---------------------------------------------------------------------------------------------------

def openssl(arguments, data=b"", password=None, option="-passin"):
    """Runs openssl; a password goes through a pipe, never through the command line or the environment."""
    command, pipes = [OPENSSL, *arguments], ()
    if password is not None:
        read, write = os.pipe()
        os.write(write, password.encode() + b"\n")
        os.close(write)
        command += [option, f"fd:{read}"]
        pipes = (read,)
    try:
        environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "OPENSSL_CONF": "/dev/null", "LC_ALL": "C"}
        return subprocess.run(command, input=data, capture_output=True, pass_fds=pipes, env=environment)
    finally:
        for pipe in pipes:
            os.close(pipe)


def must(result, what):
    if result.returncode != 0 or not result.stdout:
        raise Problem(f"{what}: openssl skončil chybou.\n{result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def check_openssl():
    try:
        text = openssl(["version"]).stdout.decode(errors="replace").strip()
    except OSError:
        raise Problem("Chýba program openssl.") from None
    found = re.match(r"OpenSSL (\d+)\.(\d+)", text)
    if not found or (int(found[1]), int(found[2])) < (3, 5):
        raise Problem(f"Treba OpenSSL 3.5 alebo novší, tu je: {text or 'neznámy'}. Použi Debian 13.")
    return text


def new_key(algorithm, password):
    """A new secret key as encrypted PKCS#8 (AES-256, scrypt), and its public part."""
    options = {"p384": ["-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-384", "-pkeyopt", "ec_param_enc:named_curve"],
               "slhdsa": ["-algorithm", "SLH-DSA-SHA2-128s"]}[algorithm]
    plain = must(openssl(["genpkey", *options]), "Tvorba kľúča")
    locked = must(openssl(["pkcs8", "-topk8", "-v2", "aes-256-cbc", *SCRYPT], plain, password, "-passout"), "Šifrovanie kľúča")
    if not locked.startswith(b"-----BEGIN ENCRYPTED PRIVATE KEY-----\n"):
        raise Problem("Kľúč sa nezašifroval.")
    return locked, raw_public(algorithm, must(openssl(["pkey", "-pubout", "-outform", "DER"], plain), "Verejný kľúč"))


def raw_public(algorithm, der):
    prefix, size = (SPKI_P384, 97) if algorithm == "p384" else (SPKI_SLHDSA, 32)
    if len(der) != len(prefix) + size or not der.startswith(prefix) or (algorithm == "p384" and der[len(prefix)] != 4):
        raise Problem("Verejný kľúč má neznámy tvar.")
    return der[len(prefix):].hex()


def public_of(algorithm, path, password):
    result = openssl(["pkey", "-in", str(path), "-pubout", "-outform", "DER"], password=password)
    if result.returncode != 0:
        raise Problem(f"Kľúč {path.name} sa nedá otvoriť – heslo nesedí, alebo je súbor poškodený.")
    return raw_public(algorithm, result.stdout)


def raw_signature(der):
    """SEQUENCE { INTEGER r, INTEGER s } -> r || s, 48 bytes each."""
    def integer(at):
        if der[at] != 2:
            raise ValueError
        value = der[at + 2:at + 2 + der[at + 1]]
        if len(value) != der[at + 1] or not value:
            raise ValueError
        return int.from_bytes(value, "big").to_bytes(48, "big"), at + 2 + der[at + 1]
    try:
        if der[0] != 0x30 or der[1] != len(der) - 2:
            raise ValueError
        r, after = integer(2)
        s, end = integer(after)
        if end != len(der):
            raise ValueError
    except (ValueError, IndexError, OverflowError):
        raise Problem("Podpis ECDSA má neznámy tvar.") from None
    return r + s


def der_signature(raw):
    parts = b""
    for half in (raw[:48], raw[48:]):
        half = half.lstrip(b"\0") or b"\0"
        half = b"\0" + half if half[0] & 0x80 else half
        parts += bytes((2, len(half))) + half
    return bytes((0x30, len(parts))) + parts


def signed_bytes(context, message):
    return context.encode("ascii") + b"\n" + message


def sign(context, message, p384, slhdsa, password):
    """The signature file: three lines, both signatures."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "b"
        path.write_bytes(signed_bytes(context, message))
        common = ["pkeyutl", "-sign", "-rawin", "-in", str(path), "-inkey"]
        der = must(openssl([*common, str(p384), "-digest", "sha384"], password=password), "Podpis ECDSA")
        slh = must(openssl([*common, str(slhdsa), "-pkeyopt", f"context-string:{context}"], password=password), "Podpis SLH-DSA")
    text = f"alg={ALGORITHMS}\np384={raw_signature(der).hex()}\nslhdsa={base64.b64encode(slh).decode()}\n".encode()
    if len(text) != SIGNATURE_SIZE:
        raise Problem(f"Podpis má {len(text)} bajtov namiesto {SIGNATURE_SIZE}.")
    return text


def parse_signature(data):
    """(r || s, SLH-DSA), or None for anything that is not exactly the one allowed form."""
    found = re.fullmatch(rb"alg=" + re.escape(ALGORITHMS.encode()) + rb"\np384=([0-9a-f]{192})\nslhdsa=([A-Za-z0-9+/]{10475}=)\n", data)
    if len(data) != SIGNATURE_SIZE or not found:
        return None
    slh = base64.b64decode(found[2])
    return (bytes.fromhex(found[1].decode()), slh) if len(slh) == 7856 and base64.b64encode(slh) == found[2] else None


def verify(context, message, signature, p384, slhdsa):
    """True only when both signatures hold."""
    parts = parse_signature(signature)
    if parts is None or not p384 or not slhdsa:
        return False
    good = True
    with tempfile.TemporaryDirectory() as folder:
        b, key, sig = (Path(folder) / name for name in ("b", "key", "sig"))
        b.write_bytes(signed_bytes(context, message))
        for spki, options, value in ((SPKI_P384 + bytes.fromhex(p384), ["-digest", "sha384"], der_signature(parts[0])),
                                     (SPKI_SLHDSA + bytes.fromhex(slhdsa), ["-pkeyopt", f"context-string:{context}"], parts[1])):
            key.write_bytes(spki)
            sig.write_bytes(value)
            result = openssl(["pkeyutl", "-verify", "-rawin", "-pubin", "-keyform", "DER", "-inkey", str(key),
                              "-in", str(b), "-sigfile", str(sig), *options])
            good &= result.returncode == 0 and b"Signature Verified Successfully" in result.stdout
    return good


# ---- the public keys -------------------------------------------------------------------------------------------

def public_text(keys):
    return "".join(f"{kind}-{pair}={keys[pair][kind]}\n" for pair in ("main", "backup") for kind in ("p384", "slhdsa"))


def parse_public(data):
    found = re.fullmatch(rb"p384-main=(04[0-9a-f]{192})\nslhdsa-main=([0-9a-f]{64})\n"
                         rb"p384-backup=(04[0-9a-f]{192})\nslhdsa-backup=([0-9a-f]{64})\n", data)
    if not found:
        raise Problem(f"Súbor {PUBLIC} nemá správny tvar (4 riadky s vyplnenými verejnými kľúčmi).")
    values = [value.decode() for value in found.groups()]
    return {"main": {"p384": values[0], "slhdsa": values[1]}, "backup": {"p384": values[2], "slhdsa": values[3]}}


def fingerprint(data):
    """32 digits to write on paper: the start of the SHA-256 of release-keys.txt (ReleaseKeys.Fingerprint in C#)."""
    digits = hashlib.sha256(data).hexdigest()[:32]
    return " ".join(digits[i:i + 4] for i in range(0, 32, 4))


# ---- the manifest ----------------------------------------------------------------------------------------------

def parse_manifest(data, now=None):
    def strict(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("dvojitý kľúč")
        return value

    def need(condition, why):
        if not condition:
            raise Problem(f"Manifest sa nedá prijať: {why}.")

    need(len(data) <= 1 << 20, "je priveľký")
    try:
        manifest = json.loads(data.decode("ascii"), object_pairs_hook=strict)
    except (ValueError, RecursionError) as error:
        raise Problem(f"Manifest sa nedá prijať: nie je to správny JSON ({error}).") from None
    need(isinstance(manifest, dict) and set(manifest) == {"format", "product", "version", "commit", "created", "files"},
         "nemá presne očakávané položky")
    need(type(manifest["format"]) is int and manifest["format"] == 2 and manifest["product"] == "iris-network",
         "je to iný formát alebo iný program")
    text = all(isinstance(manifest[key], str) for key in ("version", "commit", "created"))
    need(text and VERSION.fullmatch(manifest["version"]), "číslo verzie nemá tvar X.Y.Z")
    need(re.fullmatch(r"[0-9a-f]{40}", manifest["commit"]), "commit nemá 40 číslic")
    need(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", manifest["created"], re.ASCII), "čas nemá správny tvar")
    try:
        created = datetime.datetime.strptime(manifest["created"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        raise Problem("Manifest sa nedá prijať: čas neexistuje.") from None
    now = now or datetime.datetime.now(datetime.timezone.utc)
    need(created <= now + datetime.timedelta(minutes=10),
         f"vznikol v budúcnosti ({manifest['created']}), alebo tento počítač má zlý čas "
         f"(teraz ukazuje {now:%Y-%m-%d %H:%M} UTC; oprava: date -u -s 'RRRR-MM-DD HH:MM')")
    files = manifest["files"]
    need(isinstance(files, list) and 0 < len(files) <= 1000, "nemá zoznam súborov")
    for file in files:
        need(isinstance(file, dict) and set(file) == {"name", "size", "sha256"}, "súbor nemá presne meno, veľkosť a súčet")
        need(isinstance(file["name"], str) and NAME.fullmatch(file["name"]), "meno súboru má nedovolené znaky")
        need(type(file["size"]) is int and 0 <= file["size"] < 1 << 40, f"zlá veľkosť súboru {file['name']}")
        need(isinstance(file["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", file["sha256"]), f"zlý súčet súboru {file['name']}")
    names = [file["name"] for file in files]
    need(names == sorted(names) and len({name.lower() for name in names}) == len(names), "súbory nie sú zoradené alebo sa opakujú")
    need(not {MANIFEST, SIGNATURE} & set(names), "obsahuje sám seba")
    return manifest


def number(version):
    return tuple(int(part) for part in version.split("."))


def size_text(size):
    for unit in ("B", "kB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}".replace(".", ",")
        size /= 1000
    return f"{size:.2f} GB".replace(".", ",")


# ---- USB sticks ------------------------------------------------------------------------------------------------

class Sticks:
    """The USB sticks by their labels, mounted one after another – one free USB port is enough. With --priecinky
    the sticks are plain folders (a trial, or sticks mounted by the owner)."""

    def __init__(self, folders):
        self.folders = {}
        if folders:
            self.folders = {label: Path(folders) / label for label in (TRANSFER, MAIN, BACKUP, COPY)}
        self.root = Path("/run/iris-podpis")

    def find(self, label):
        result = subprocess.run(["lsblk", "--json", "--paths", "--output", "PATH,LABEL,MOUNTPOINTS"], capture_output=True, text=True)
        if result.returncode != 0:
            raise Problem("Zoznam diskov sa nedá prečítať (lsblk).")
        found, queue = [], list(json.loads(result.stdout)["blockdevices"])
        while queue:
            device = queue.pop()
            queue += device.get("children") or []
            # a label that udev has not told (yet) is read from the disk itself
            if (device.get("label") or self.read_label(device["path"])) == label:
                found.append(device)
        if len({device["path"] for device in found}) > 1:
            raise Problem(f"Naraz sú zasunuté dva USB s názvom {label}. Nechaj len správny a začni znova.")
        return found[0] if found else None

    @staticmethod
    def read_label(path):
        result = subprocess.run(["blkid", "-c", "/dev/null", "-s", "LABEL", "-o", "value", path], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else ""

    def open(self, label):
        """The folder of the stick; asks for it until it is there."""
        if self.folders:
            if not self.folders[label].is_dir():
                raise Problem(f"Priečinok {self.folders[label]} neexistuje.")
            return self.folders[label]
        while (device := self.find(label)) is None:
            ask(f"\n>>> Zasuň USB {label}, počkaj 5 sekúnd a stlač Enter: ")
        for mounted in device.get("mountpoints") or []:
            if mounted:
                return Path(mounted)
        folder = self.root / label
        folder.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(["mount", "-o", "nosuid,nodev,noexec", device["path"], str(folder)], capture_output=True, text=True)
        if result.returncode != 0:
            raise Problem(f"USB {label} sa nedá pripojiť: {result.stderr.strip()}")
        return folder

    def close(self, label, tell=True):
        """Everything written, the stick may be pulled out."""
        if self.folders:
            return
        device = self.find(label)
        for mounted in (device or {}).get("mountpoints") or []:
            if mounted:
                os.sync()
                result = subprocess.run(["umount", mounted], capture_output=True, text=True)
                if result.returncode != 0:
                    raise Problem(f"USB {label} sa nedá odpojiť: {result.stderr.strip()}. Napíš  cd /  a začni znova.")
        if device and tell:
            say(f"    USB {label} môžeš vytiahnuť.")

    def close_all(self):
        for label in (TRANSFER, MAIN, BACKUP, COPY):
            try:
                self.close(label, tell=False)
            except (Problem, OSError):
                pass


def write_new(path, data):
    """A new file, never over another one."""
    with open(path, "xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def write_over(path, data):
    """Replaces a file at once, so that a pulled stick leaves the old or the new one."""
    new = path.with_name(path.name + ".nove")
    with open(new, "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(new, path)


def key_path(folder, pair, algorithm):
    return folder / f"iris-{'hlavny' if pair == 'main' else 'zalozny'}-{algorithm}.pem"


# ---- talking with the owner ------------------------------------------------------------------------------------

def ask(question):
    sys.stdout.write(question)
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        raise Problem("Vstup sa skončil.")
    return line.rstrip("\n")


def ask_password(question):
    return getpass.getpass(question) if sys.stdin.isatty() else ask(question)


def suggested_password():
    """Seven words of two syllables, about 86 bits; no y, z or signs, which move with the keyboard layout."""
    syllable = lambda: secrets.choice("bdfghklmnprstv") + secrets.choice("aeiou")
    return " ".join(syllable() + syllable() for _ in range(7))


def choose_password():
    say("\nHESLO KĽÚČOV – najmenej 16 znakov. Pri písaní sa nezobrazuje.")
    say("Návrh, ktorý práve vznikol (môžeš ho použiť alebo si zvoliť vlastné):\n")
    say(f"    {suggested_password()}\n")
    say("Zapíš si heslo na papier TERAZ, aj s medzerami. Bez neho sa kľúče nedajú otvoriť nikdy.")
    while True:
        password = ask_password("Napíš heslo: ")
        if len(password) < 16:
            say("  Je krátke – treba aspoň 16 znakov. Znova.")
        elif not re.fullmatch(r"[ -~]+", password) or password != password.strip():
            say("  Použi len znaky bez dĺžňov a mäkčeňov, bez medzery na začiatku a na konci. Znova.")
        elif len(set(password)) < 6:
            say("  Je príliš jednoduché. Znova.")
        elif ask_password("Napíš heslo ešte raz: ") != password:
            say("  Heslá sa nezhodujú. Znova od začiatku.")
        else:
            if re.search(r"[^A-XNa-x ]", password):
                say("  Pozor: y, z, číslice a znaky sú na slovenskej klávesnici inde. Pri podpisovaní použi rovnakú klávesnicu.")
            return password


def check_offline():
    """Nothing but the loopback may be connected, and no swap on a disk may catch a key."""
    for interface in sorted(Path("/sys/class/net").iterdir()):
        if interface.name == "lo" or not (interface / "operstate").exists():
            continue
        try:
            carrier = (interface / "carrier").read_text().strip()
        except OSError:  # an interface that is down has no carrier to read
            carrier = "0"
        if carrier == "1" or (interface / "operstate").read_text().strip() == "up":
            raise Problem(f"Počítač je v sieti ({interface.name}). Vytiahni sieťový kábel, vypni Wi-Fi a začni znova.")
    if len(Path("/proc/swaps").read_text().splitlines()) > 1:
        raise Problem("Systém odkladá pamäť na disk. Napíš: swapoff -a   a začni znova.")


# ---- making the keys -------------------------------------------------------------------------------------------

def make_keys(options):
    sticks = Sticks(options.priecinky)
    version = check_openssl()
    if options.skuska:
        say("*** SKÚŠKA – tieto kľúče sa NESMÚ použiť na skutočné vydanie ***")
    else:
        check_offline()
        if os.geteuid() != 0:
            raise Problem("Spusti to ako root: najprv napíš  sudo -i")
    say(f"{version}, počítač je bez siete." if not options.skuska else version)
    public_name = "release-keys-SKUSKA.txt" if options.skuska else PUBLIC
    plan = ((MAIN, ("main",)), (BACKUP, ("backup",)), (COPY, ("main", "backup")))
    say("\nVytvorím dva páry kľúčov:")
    say("  USB IRIS-1  hlavný pár")
    say("  USB IRIS-2  záložný pár")
    say("  USB IRIS-3  kópia oboch")

    def must_be_new(label, folder):
        old = sorted(path.name for path in folder.iterdir()
                     if path.name.startswith("iris-") and path.suffix == ".pem" or path.name in (RECORD, PUBLIC, public_name))
        if old:
            raise Problem(f"Na USB {label} už je: {', '.join(old)}. Existujúce kľúče nikdy neprepíšem.")

    must_be_new(TRANSFER, sticks.open(TRANSFER))
    sticks.close(TRANSFER)
    password = choose_password()

    say("\nVytváram kľúče (pár sekúnd)…")
    secret, public = {}, {}
    for pair in PAIRS:
        secret[pair], public[pair] = {}, {}
        for algorithm in ("p384", "slhdsa"):
            secret[pair][algorithm], public[pair][algorithm] = new_key(algorithm, password)
    text = public_text(public).encode()
    parse_public(text)

    program = [(name, (Path(__file__).resolve().parent / name).read_bytes()) for name in ("podpisat.sh", "podpis.py")]
    written = []
    try:
        for label, pairs in plan:
            folder = sticks.open(label)
            must_be_new(label, folder)
            say(f"\nUSB {label}: zapisujem")
            for pair in pairs:
                for algorithm in ("p384", "slhdsa"):
                    path = key_path(folder, pair, algorithm)
                    write_new(path, secret[pair][algorithm])
                    written.append((label, path.name))
            # the signing program stays with the keys: the stick IRIS-PRENOS also visits computers in the network
            for name, data in (*program, (RECORD, b"version=0.0.0\nsha256=" + b"0" * 64 + b"\n"), (public_name, text)):
                write_new(folder / name, data)
                written.append((label, name))
            sticks.close(label, tell=False)
            # read again from the stick itself: open with the password, sign a trial text, check with the public key
            folder = sticks.open(label)
            for pair in pairs:
                paths = {algorithm: key_path(folder, pair, algorithm) for algorithm in ("p384", "slhdsa")}
                for algorithm, path in paths.items():
                    if public_of(algorithm, path, password) != public[pair][algorithm]:
                        raise Problem(f"Kľúč na USB {label} sa po zápise prečítal inak. Vymeň tento USB.")
                message = b"skuska " + secrets.token_hex(16).encode()
                trial = sign(TRIAL_CONTEXT, message, paths["p384"], paths["slhdsa"], password)
                if not verify(TRIAL_CONTEXT, message, trial, **public[pair]) or verify(CONTEXT, message, trial, **public[pair]):
                    raise Problem(f"Skúšobný podpis z USB {label} nesedí. Vymeň tento USB.")
                say(f"    {PAIRS[pair]} pár: uložený, otvorený heslom, skúšobný podpis sedí")
            if (folder / public_name).read_bytes() != text:
                raise Problem(f"USB {label} číta chybne. Vymeň ho.")
            sticks.close(label)
        folder = sticks.open(TRANSFER)
        write_new(folder / public_name, text)
        written.append((TRANSFER, public_name))
        sticks.close(TRANSFER)
    except BaseException:
        # only files of this very run, so that it can be started again from the beginning
        if written:
            say("\nNiečo sa nepodarilo, upratujem nedokončené súbory tohto behu…")
        for label, name in written:
            try:
                if sticks.folders or sticks.find(label):
                    (sticks.open(label) / name).unlink(missing_ok=True)
                else:
                    say(f"  Na USB {label} ostal nedokončený súbor {name} – pred ďalším pokusom ho zmaž.")
            except (Problem, OSError):
                say(f"  Na USB {label} ostal nedokončený súbor {name} – pred ďalším pokusom ho zmaž.")
        raise
    say("\n" + "=" * 70)
    say("HOTOVO. Odpíš si na papier ODTLAČOK verejných kľúčov:\n")
    say(f"    {fingerprint(text)}\n")
    say(f"Na USB {TRANSFER} je súbor {public_name}. Len ten patrí do IRIS.")
    say("USB IRIS-1, IRIS-2 a IRIS-3 nikdy nezasúvaj do počítača, ktorý je v sieti.")
    say("=" * 70)


# ---- signing ---------------------------------------------------------------------------------------------------

def read_record(path):
    try:
        found = re.fullmatch(rf"version=({VERSION.pattern})\nsha256=([0-9a-f]{{64}})\n", path.read_text("ascii"))
    except (OSError, ValueError):
        found = None
    if not found:
        raise Problem(f"Na USB chýba alebo je poškodený záznam {RECORD}. Nepodpisujem – ozvi sa vláknu IRIS.")
    return found[1], found[5]


def sign_release(options):
    sticks = Sticks(options.priecinky)
    check_openssl()
    if options.skuska:
        say("*** SKÚŠKA ***")
    else:
        check_offline()
        if os.geteuid() != 0:
            raise Problem("Spusti to ako root: najprv napíš  sudo -i")
    pair = "backup" if options.zalozny else "main"
    label = COPY if options.kopia else BACKUP if options.zalozny else MAIN
    sticks.close(label, tell=False)  # this program came from it and runs from memory
    transfer = sticks.open(TRANSFER)
    path = transfer / options.manifest
    if not path.is_file():
        raise Problem(f"Na USB {TRANSFER} nie je súbor {options.manifest}.")
    if path.stat().st_size > 1 << 20:
        raise Problem("Manifest je priveľký.")
    data = path.read_bytes()
    sticks.close(TRANSFER)
    manifest = parse_manifest(data)
    digest = hashlib.sha256(data).hexdigest()

    say("\n" + "=" * 70)
    say(f"Verzia:   {manifest['version']}")
    say(f"Commit:   {manifest['commit']}")
    say(f"Vznikla:  {manifest['created']}")
    say(f"Súborov:  {len(manifest['files'])}, spolu {size_text(sum(file['size'] for file in manifest['files']))}")
    for file in manifest["files"]:
        say(f"  {size_text(file['size']):>10}  {file['name']}")
    say(f"Súčet manifestu (SHA-256):\n  {digest}")
    say("=" * 70)

    folder = sticks.open(label)
    last, last_digest = read_record(folder / RECORD)
    again = last == manifest["version"] and last_digest == digest
    if number(manifest["version"]) <= number(last) and not again:
        raise Problem(f"Týmto párom už bola podpísaná verzia {last}. Verziu {manifest['version']} nepodpíšem – nová musí byť vyššia.")
    say(f"Naposledy podpísaná týmto párom: {last if last != '0.0.0' else 'zatiaľ nič'}" + (" (presne tento súbor)" if again else ""))
    say("\nPorovnaj verziu, commit a súčet s tým, čo ukazuje GitHub.")
    if ask("Ak sedia, opíš číslo verzie (inak len Enter): ").strip() != manifest["version"]:
        raise Problem("Verzia nie je potvrdená. Nič som nepodpísal.")
    public = parse_public((folder / ("release-keys-SKUSKA.txt" if options.skuska else PUBLIC)).read_bytes())[pair]
    paths = {algorithm: key_path(folder, pair, algorithm) for algorithm in ("p384", "slhdsa")}
    for attempt in range(3):
        password = ask_password("Heslo kľúčov: ")
        try:
            if any(public_of(algorithm, path, password) != public[algorithm] for algorithm, path in paths.items()):
                raise Problem("Kľúč na USB nepatrí k verejným kľúčom vedľa neho. Nepodpisujem.")
            break
        except Problem as problem:
            if attempt == 2 or "nepatrí" in str(problem):
                raise
            say(f"  {problem} Znova.")
    say(f"Podpisujem ({PAIRS[pair]} pár)…")
    signature = sign(CONTEXT, data, paths["p384"], paths["slhdsa"], password)
    if not verify(CONTEXT, data, signature, **public):
        raise Problem("Podpis po vytvorení nesedí. Nič som nezapísal.")
    # the record first: once a signature may exist, a lower version is refused; the same file may be signed again
    write_over(folder / RECORD, f"version={manifest['version']}\nsha256={digest}\n".encode())
    sticks.close(label)

    transfer = sticks.open(TRANSFER)
    if (transfer / options.manifest).read_bytes() != data:
        raise Problem("Manifest na USB sa medzitým zmenil. Podpis nezapisujem.")
    target = transfer / Path(options.manifest).with_suffix(".sig").name
    if target.exists():
        count = 1
        while (kept := target.with_name(f"{target.name}.predosly-{count}")).exists():
            count += 1
        os.rename(target, kept)
    write_new(target, signature)
    sticks.close(TRANSFER, tell=False)
    written = (sticks.open(TRANSFER) / target.name).read_bytes()
    if written != signature or not verify(CONTEXT, data, written, **public):
        raise Problem("Podpis sa z USB prečítal inak, než sa zapísal. Vymeň USB a podpíš znova.")
    sticks.close(TRANSFER)
    say("\n" + "=" * 70)
    say(f"HOTOVO. Verzia {manifest['version']} je podpísaná: {target.name} ({len(signature)} B), podpis overený.")
    say("=" * 70)


# ---- checking --------------------------------------------------------------------------------------------------

def file_sum(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_release(options):
    keys = Path(options.kluce) if options.kluce else None
    if keys is None:
        here = Path(options.skripty)
        keys = next((path for path in (here / PUBLIC, here.parent / "lab" / PUBLIC) if path.is_file()), None)
    if keys is None or not keys.is_file():
        raise Problem(f"Chýba súbor {PUBLIC} (zadaj ho: --kluce <súbor>).")
    public_data = keys.read_bytes()
    public = parse_public(public_data)
    say(f"Odtlačok verejných kľúčov: {fingerprint(public_data)}")
    if options.odtlacok:
        return
    say("  Porovnaj ho s papierom.")
    check_openssl()
    folder = Path(options.priecinok)
    try:
        data, signature = (folder / MANIFEST).read_bytes(), (folder / SIGNATURE).read_bytes()
    except OSError:
        raise Problem(f"V priečinku chýba {MANIFEST} alebo {SIGNATURE}.") from None
    signer = next((pair for pair in PAIRS if verify(CONTEXT, data, signature, **public[pair])), None)
    if signer is None:
        raise Problem("PODPIS NEPLATÍ. Nič z tohto priečinka nepoužívaj.")
    manifest = parse_manifest(data)
    say(f"Podpis platí ({PAIRS[signer]} pár): verzia {manifest['version']}, commit {manifest['commit'][:12]}, {manifest['created']}")
    if options.len_podpis:
        return
    bad = missing = 0
    for file in manifest["files"]:
        path = folder / file["name"]
        if not path.is_file():
            missing += 1
            say(f"  chýba     {file['name']}")
        elif path.stat().st_size != file["size"] or file_sum(path) != file["sha256"]:
            bad += 1
            say(f"  ZMENENÝ   {file['name']}")
        else:
            say(f"  v poriadku {file['name']}")
    extra = sorted({path.name for path in folder.iterdir()} - {file["name"] for file in manifest["files"]} - {MANIFEST, SIGNATURE})
    for name in extra:
        say(f"  NEPODPÍSANÝ {name}")
    if bad or extra or (missing and not options.len_stiahnute):
        raise Problem(f"Nesedí: zmenené {bad}, chýbajúce {missing}, nepodpísané {len(extra)}.")
    say(f"VŠETKO SEDÍ: {len(manifest['files']) - missing} súborov" + (f", nestiahnutých {missing}" if missing else "") + ".")


def main():
    os.umask(0o077)
    for stream in (sys.stdin, sys.stdout, sys.stderr):  # the live system may run without a locale
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="podpis.py", add_help=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("vytvorit", "podpisat"):
        command = commands.add_parser(name)
        command.add_argument("--priecinky", help="priečinok s podpriečinkami IRIS-PRENOS, IRIS-1, IRIS-2, IRIS-3 namiesto USB")
        command.add_argument("--skuska", action="store_true", help="skúška so skúšobnými kľúčmi, aj v sieti")
    command.add_argument("--zalozny", action="store_true", help="podpísať záložným párom (USB IRIS-2)")
    command.add_argument("--kopia", action="store_true", help="vziať kľúče z kópie (USB IRIS-3)")
    command.add_argument("--manifest", default=MANIFEST, help=f"iný súbor na USB {TRANSFER} (nácvik)")
    command = commands.add_parser("overit")
    command.add_argument("priecinok", nargs="?", default=".")
    command.add_argument("--kluce", help=f"súbor {PUBLIC}")
    command.add_argument("--len-podpis", action="store_true", help="súbory vydania nekontrolovať")
    command.add_argument("--len-stiahnute", action="store_true", help="chýbajúce súbory nevadia")
    command.add_argument("--odtlacok", action="store_true", help="len ukázať odtlačok verejných kľúčov")
    command.add_argument("--skripty", default=str(Path(__file__).resolve().parent), help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.command == "podpisat" and not NAME.fullmatch(options.manifest):
        parser.error("zlé meno manifestu")
    if options.command != "overit" and options.skuska and not options.priecinky:
        parser.error("--skuska potrebuje --priecinky")
    try:
        {"vytvorit": make_keys, "podpisat": sign_release, "overit": check_release}[options.command](options)
        return 0
    except Problem as problem:
        say(f"\nCHYBA: {problem}")
    except OSError as error:
        say(f"\nCHYBA: {error.strerror or error} {error.filename or ''}")
    except KeyboardInterrupt:
        say("\nPrerušené.")
    finally:
        if options.command != "overit" and not options.priecinky:
            Sticks(None).close_all()
    return 1


if __name__ == "__main__":
    sys.exit(main())
