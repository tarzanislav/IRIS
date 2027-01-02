"""The guide of the keys on the real live image of Debian 13, in a virtual machine without any network card: the owner's
commands typed on its console, four USB sticks with the labels of the guide. Only in CI (qemu).

  python3 -I skuska-live.py KERNEL INITRD ISO FOLDER_WITH_THE_IMAGES_OF_THE_STICKS"""
import codecs
import os
import re
import selectors
import subprocess
import sys
import time

PASSWORD = "bado kelu nimo tefa rusi pova"


class Console:
    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.text, self.read = "", 0
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")  # a letter may come in two pieces

    def wait(self, pattern, seconds):
        """Waits for a text after the last one found."""
        end = time.monotonic() + seconds
        while True:
            found = re.compile(pattern).search(self.text, self.read)
            if found:
                self.read = found.end()
                return found
            if time.monotonic() > end or self.process.poll() is not None:
                print(f"\n::error title=live::'{pattern}' did not come")
                self.process.kill()
                raise SystemExit(1)
            if self.selector.select(1):
                piece = self.decoder.decode(os.read(self.process.stdout.fileno(), 65536))
                self.text += piece
                sys.stdout.write(piece)
                sys.stdout.flush()

    def type(self, line):
        for character in line + "\r":  # as fast as a person types, so that nothing is lost
            self.process.stdin.write(character.encode())
            self.process.stdin.flush()
            time.sleep(0.02)


def main():
    kernel, initrd, iso, folder = sys.argv[1:]
    command = ["qemu-system-x86_64", "-enable-kvm", "-m", "2048", "-smp", "2", "-nic", "none", "-nographic", "-cdrom", iso,
               "-kernel", kernel, "-initrd", initrd, "-append", "boot=live components console=ttyS0,115200", "-device", "qemu-xhci"]
    for label in ("PRENOS", "1", "2", "3"):
        command += ["-drive", f"if=none,id=d{label},format=raw,file={folder}/{label}.img", "-device", f"usb-storage,drive=d{label}"]
    console = Console(command)
    if console.wait(r"login: |user@debian:~\$ ", 300)[0] == "login: ":
        console.type("user")
        console.wait("Password: ", 30)
        console.type("live")
        console.wait(r"user@debian:~\$ ", 60)
    console.type("sudo -i")
    console.wait("root@debian:~# ", 30)
    console.type("swapon --show; mount /dev/disk/by-label/IRIS-PRENOS /mnt")
    console.wait("root@debian:~# ", 30)
    console.type("sha256sum /mnt/*")
    console.wait("root@debian:~# ", 30)
    console.type("bash /mnt/kluce-vytvorit.sh")
    for question in ("Napíš heslo: ", "Napíš heslo ešte raz: "):
        console.wait(question, 60)
        console.type(PASSWORD)
    console.wait("HOTOVO", 240)
    console.wait("root@debian:~# ", 30)
    for label, options in (("IRIS-1", ""), ("IRIS-2", " --zalozny"), ("IRIS-3", " --kopia")):
        console.type(f"mount /dev/disk/by-label/{label} /mnt")
        console.wait("root@debian:~# ", 30)
        console.type(f"bash /mnt/podpisat.sh{options} --manifest nacvik-manifest.json")
        console.wait("opíš číslo verzie", 60)
        console.type("0.0.1")
        console.wait("Heslo kľúčov: ", 60)
        console.type(PASSWORD)
        console.wait(r"HOTOVO\. Verzia 0\.0\.1 je podpísaná", 120)
        console.wait("root@debian:~# ", 30)
    if PASSWORD in console.text:
        print("::error title=live::the password was shown")
        raise SystemExit(1)
    console.type("poweroff")
    console.process.wait(120)
    print("::notice title=live::keys made and a manifest signed on the live image of Debian 13")


main()
