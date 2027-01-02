#!/usr/bin/env bash
# Installs the IRIS hub (the coordinating server of the computing network) on Debian or Ubuntu with systemd. Run as
# root from the folder with the files of the hub (iris-hub-linux-x64 or iris-hub-linux-arm64, the units, this script):
#
#   bash install.sh [--backup DIR] [--port N] [--start FILE] [--fonts] [--options "…"]
#   bash install.sh --restore FILE
#
#   --backup DIR    a second place for the model after every round (e.g. a folder of a Samba share); created when
#                   missing, otherwise the hub only gets the right to write into it (an ACL), nothing else changes
#   --port N        the port the computers and the console connect to (47620)
#   --start FILE    the model to begin with (an iris-ocr-train file), when the hub has none yet
#   --fonts         installs free fonts of Debian with which the hub measures how well the model reads
#   --options "…"   further options of "iris-hub run" (e.g. "--round 10 --from 15:00 --until 06:00")
#   --restore FILE  puts back the state from before the change to 0.7.0 (the archive this script made then)
#
# What it does: a system user iris-hub without login, the program in /opt/iris-hub, the data in /var/lib/iris-hub
# (model, keys, history), the programs waiting for the computers in /var/lib/iris-hub-updates (only root writes there),
# the options in /etc/default/iris-hub, the services iris-hub, the daily look for a new version and the updater that
# the console starts. Nothing else of the system is changed – no Samba, no other service; a firewall only when ufw is
# on (one rule for the port). Running it again updates the program and keeps the data and the keys.
#
# Over a version before 0.7.0 it first puts the whole state aside (/root/iris-hub-pred-0.7.0-….tar), keeps the model,
# the history, the settings and the schedules, and makes new keys for every console; the computers get keys of their
# own with "iris-hub enroll". Removal: bash /opt/iris-hub/uninstall.sh
set -euo pipefail
umask 022

say() { printf '%s\n' "$*"; }
fail() { printf 'CHYBA: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || fail "spusti to ako root"
command -v systemctl >/dev/null || fail "treba systemd"
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
units=(iris-hub.service iris-hub-check.service iris-hub-update.service iris-hub-update.timer iris-hub-update.path)
# what root does in the folder of the hub, it does with the rights of the hub
as_hub() { runuser -u iris-hub -- "$@"; }
stop_all() {
  local unit
  for unit in iris-hub-update.path iris-hub-update.timer iris-hub-update.service iris-hub-check.service iris-hub.service; do
    systemctl stop "$unit" 2>/dev/null || true
  done
}

backup="" port="" start="" fonts=no options="" restore=""
while [ $# -gt 0 ]; do
  case "$1" in
    --backup) backup=${2:?--backup needs a folder}; shift 2 ;;
    --port) port=${2:?--port needs a number}; shift 2 ;;
    --start) start=${2:?--start needs a file}; shift 2 ;;
    --fonts) fonts=yes; shift ;;
    --options) options=${2:?--options needs text}; shift 2 ;;
    --restore) restore=${2:?--restore needs a file}; shift 2 ;;
    *) fail "neznáma voľba $1" ;;
  esac
done
[ -z "$port" ] || [[ "$port" =~ ^[0-9]+$ && "$port" -ge 1024 && "$port" -le 65535 ]] || fail "--port musí byť 1024 až 65535"

# ---- back to the state before 0.7.0; the state of now goes aside, nothing is lost
if [ -n "$restore" ]; then
  [ -f "$restore" ] || fail "súbor $restore neexistuje"
  [ "$(stat -c '%u' "$restore")" = 0 ] || fail "$restore nepatrí správcovi (root)"
  tar -tf "$restore" var/lib/iris-hub/agent.key opt/iris-hub/iris-hub >/dev/null 2>&1 || fail "$restore nie je záloha servera IRIS"
  say "IRIS server: vraciam stav zo zálohy"
  stop_all
  for unit in "${units[@]}"; do systemctl disable --quiet "$unit" 2>/dev/null || true; done
  left=/root/iris-hub-0.7.0-odlozeny-$(date +%Y%m%d-%H%M%S)
  install -d -m 0700 "$left"
  # each under its whole path: two of them have the same name
  for path in /var/lib/iris-hub /var/lib/iris-hub-updates /opt/iris-hub /etc/default/iris-hub /etc/systemd/system/iris-hub.service.d "${units[@]/#//etc/systemd/system/}"; do
    if [ -e "$path" ]; then
      install -d -m 0700 "$left$(dirname "$path")"
      mv "$path" "$left$path"
    fi
  done
  tar -xpf "$restore" -C / --numeric-owner
  systemctl daemon-reload
  systemctl enable --quiet iris-hub.service iris-hub-update.path
  systemctl restart iris-hub.service
  systemctl start iris-hub-update.path
  sleep 2
  systemctl is-active --quiet iris-hub.service || fail "starý server sa nerozbehol (journalctl -u iris-hub)"
  rm -f /root/iris-hub-prechod
  say "HOTOVO: beží $(/opt/iris-hub/iris-hub version). Denné automatické aktualizácie sú vypnuté."
  say "Stav novej verzie je odložený v $left."
  exit 0
fi

case "$(uname -m)" in
  x86_64) arch=x64 ;;
  aarch64 | arm64) arch=arm64 ;;
  *) fail "pre tento procesor ($(uname -m)) program nie je" ;;
esac
program="$here/iris-hub-linux-$arch"
[ -f "$program" ] || program="$here/iris-hub"
[ -f "$program" ] || fail "vedľa skriptu chýba iris-hub-linux-$arch"
for unit in "${units[@]}" uninstall.sh; do
  [ -f "$here/$unit" ] || fail "vedľa skriptu chýba $unit"
done
if [ -n "$start" ]; then [ -f "$start" ] || fail "--start: súbor $start neexistuje"; fi

# the program is tried in a folder of root before anything of a running server is touched
install -d -m 0755 -o root -g root /opt/iris-hub
install -m 0755 -o root -g root "$program" /opt/iris-hub/iris-hub.new
new=$(/opt/iris-hub/iris-hub.new version) || { rm -f /opt/iris-hub/iris-hub.new; fail "program sa na tomto systéme nespustí, nič sa nezmenilo"; }
new=${new#iris-hub }
say "IRIS server: inštalujem $new ($arch)"

# ---- over a version before 0.7.0 (one key for all computers): the whole state aside first
# (a change that was interrupted goes on with the archive it made first: what is there now is no longer the state before)
change=no aside="" open=/root/iris-hub-prechod
if [ -e "$open" ]; then
  change=yes
  aside=$(head -1 "$open")
  [ -f "$aside" ] || fail "predošlá inštalácia sa nedokončila a jej záloha $aside chýba; napíš vláknu IRIS, nič som nezmenil"
  stop_all
  say "  pokračujem v nedokončenej inštalácii, záloha starého stavu: $aside"
elif [ -e /var/lib/iris-hub/agent.key ]; then
  change=yes
  stop_all
  aside=/root/iris-hub-pred-0.7.0-$(date +%Y%m%d-%H%M%S).tar
  parts=(var/lib/iris-hub opt/iris-hub)
  for part in etc/default/iris-hub etc/systemd/system/iris-hub.service.d; do [ ! -e "/$part" ] || parts+=("$part"); done
  for unit in "${units[@]}"; do [ ! -e "/etc/systemd/system/$unit" ] || parts+=("etc/systemd/system/$unit"); done
  if ! (umask 077; tar -cpf "$aside.nedokoncena" -C / --numeric-owner --exclude=opt/iris-hub/iris-hub.new "${parts[@]}" &&
    mv "$aside.nedokoncena" "$aside" && printf '%s\n' "$aside" > "$open"); then
    rm -f "$aside.nedokoncena"
    systemctl start iris-hub.service iris-hub-update.path || true
    fail "záloha $aside sa nepodarila (miesto na disku?), server beží ďalej po starom"
  fi
  say "  záloha starého stavu: $aside (sú v nej staré kľúče, číta ju len root)"
fi

if ! id iris-hub >/dev/null 2>&1; then
  useradd --system --user-group --home-dir /var/lib/iris-hub --no-create-home --shell /usr/sbin/nologin --comment "IRIS hub" iris-hub
  say "  používateľ iris-hub (systémový, bez prihlásenia)"
fi

# a running hub keeps its old file until it starts again
mv -f /opt/iris-hub/iris-hub.new /opt/iris-hub/iris-hub
install -m 0755 -o root -g root "$here/uninstall.sh" /opt/iris-hub/uninstall.sh
say "  program: /opt/iris-hub/iris-hub"

# the data: model, keys, history – only the hub reads them; the programs for the computers: only root writes them
install -d -m 0750 -o iris-hub -g iris-hub /var/lib/iris-hub
install -d -m 0755 -o root -g root /var/lib/iris-hub-updates
if [ "$change" = yes ]; then
  # the updater before 0.7.0 worked in the folder of the hub as root: its files go (they are in the archive), the rest
  # belongs to the hub
  rm -rf /var/lib/iris-hub/updates
  rm -f /var/lib/iris-hub/update-result.json /var/lib/iris-hub/update-request /var/lib/iris-hub/logs/update.log /var/lib/iris-hub/logs/update.1.log
  find /var/lib/iris-hub -xdev -user root -exec chown -h iris-hub:iris-hub {} +
fi
if [ -n "$start" ] && [ ! -f /var/lib/iris-hub/lab-model.iris ]; then
  as_hub sh -c 'umask 027; set -C; cat > /var/lib/iris-hub/lab-model.iris' < "$start"
  say "  začiatočný model: $start"
fi

# keys: kept, when this is 0.7.0 over itself; new ones for every console after the change
if [ "$change" = yes ]; then
  install -d -m 0700 -o root -g root /root/iris-kluce-konzol
  rm -f /root/iris-kluce-konzol/*.key
  consoles=$(/opt/iris-hub/iris-hub console-key list)
  for name in $(tail -n +2 <<< "$consoles"); do
    /opt/iris-hub/iris-hub console-key remove "$name" >/dev/null
    /opt/iris-hub/iris-hub console-key add "$name" --out /root/iris-kluce-konzol >/dev/null
  done
  as_hub rm -f /var/lib/iris-hub/console.key
fi
/opt/iris-hub/iris-hub keys --folder /var/lib/iris-hub >/dev/null
if [ "$change" = yes ]; then
  (umask 077; as_hub cat /var/lib/iris-hub/console.key > /root/iris-kluce-konzol/console.key)
fi

# the backup folder: created for the hub, or the hub gets the right to write into an existing one (ACL)
if [ -n "$backup" ]; then
  backup=$(realpath -m "$backup")
  if [ ! -d "$backup" ]; then
    install -d -m 0755 -o iris-hub -g iris-hub "$backup"
    say "  priečinok na kópie modelu vytvorený: $backup"
  elif ! as_hub test -w "$backup"; then
    if command -v setfacl >/dev/null; then
      setfacl -m u:iris-hub:rwx "$backup"
      setfacl -d -m u:iris-hub:rwx "$backup"
      say "  server smie zapisovať do $backup (ACL; vlastník a ostatné práva sa nezmenili)"
    else
      say "  POZOR: server nemôže zapisovať do $backup a chýba setfacl (apt install acl, potom spusti znova)"
    fi
  fi
fi

# options: kept from an earlier install unless new ones are given
if [ ! -f /etc/default/iris-hub ] || [ -n "$backup$port$options" ]; then
  current=""
  [ -z "$backup" ] || current="$current --backup $backup"
  [ -z "$port" ] || current="$current --port $port"
  [ -z "$options" ] || current="$current $options"
  cat > /etc/default/iris-hub <<CONF
# Options of the IRIS hub ("iris-hub run"); after a change: systemctl restart iris-hub
# e.g. --backup <folder> --port 47620 --round 10 --from 15:00 --until 06:00 --weekends yes --duty 0.5 --cores 0.5
#      --eco yes --wake yes --sentences <folder> --fonts /usr/share/fonts
IRIS_HUB_OPTIONS="${current# }"
CONF
  chmod 0644 /etc/default/iris-hub
fi
# from 0.7.0 nothing is installed without the console: the old switch is gone
sed -i -E 's/ *--auto-update[ =]+(yes|no)//g' /etc/default/iris-hub
# shellcheck disable=SC1091
. /etc/default/iris-hub
backup_now=$(printf '%s\n' "$IRIS_HUB_OPTIONS" | sed -nE 's/.*--backup[ =]+([^ ]+).*/\1/p')
port_now=$(printf '%s\n' "$IRIS_HUB_OPTIONS" | sed -nE 's/.*--port[ =]+([0-9]+).*/\1/p')
port_now=${port_now:-47620}

# the services: the hub, the daily look for a new version (only looks) and the updater, which only the console starts
for unit in "${units[@]}"; do install -m 0644 -o root -g root "$here/$unit" /etc/systemd/system/; done
rm -f /etc/systemd/system/iris-hub.service.d/backup.conf
if [ -n "$backup_now" ]; then
  install -d -m 0755 /etc/systemd/system/iris-hub.service.d
  printf '[Service]\nReadWritePaths=%s\n' "$backup_now" > /etc/systemd/system/iris-hub.service.d/backup.conf
fi
systemctl daemon-reload
systemctl enable --quiet iris-hub.service iris-hub-update.timer iris-hub-update.path
systemctl restart iris-hub.service
systemctl restart iris-hub-update.timer iris-hub-update.path

if [ "$fonts" = yes ]; then
  say "  inštalujem voľné písma Debianu"
  DEBIAN_FRONTEND=noninteractive apt-get install -y -q fonts-dejavu-core fonts-liberation2 fonts-crosextra-carlito fonts-crosextra-caladea >/dev/null
fi

# a firewall only when ufw is on: one rule for the port of the hub
if command -v ufw >/dev/null && grep -q "^Status: active" <<< "$(ufw status 2>/dev/null || true)"; then
  ufw allow "$port_now/tcp" comment "IRIS hub" >/dev/null
  say "  ufw: povolený port $port_now/tcp"
fi

sleep 2
if ! systemctl is-active --quiet iris-hub.service; then
  systemctl status --no-pager iris-hub.service || true
  [ "$change" = no ] || say "Späť k starému stavu: bash install.sh --restore $aside"
  fail "server sa nerozbehol (pozri vyššie alebo journalctl -u iris-hub)"
fi
rm -f "$open"
say "HOTOVO: server IRIS $new beží na porte $port_now."
say ""
say "Čo ďalej:"
if [ "$change" = yes ]; then
  say " 1. Nové kľúče konzol sú v /root/iris-kluce-konzol. Každý patrí len na svoju konzolu, staré už neplatia:"
  for key in /root/iris-kluce-konzol/*.key; do
    name=$(basename "$key" .key)
    if [ "$name" = console ]; then say "      console.key → hlavná konzola"; else say "      $name.key → konzola $name"; fi
  done
  say "    Keď sú na konzolách, zmaž ich tu: rm -r /root/iris-kluce-konzol"
  say " 2. Prvotné kľúče pre počítače: /opt/iris-hub/iris-hub enroll start"
  say " 3. Ak niečo nesedí, späť k starému stavu: bash install.sh --restore $aside"
else
  say " - Kľúč hlavnej konzoly je /var/lib/iris-hub/console.key. Patrí len na konzolu."
  say " - Prvotné kľúče pre počítače: /opt/iris-hub/iris-hub enroll start"
fi
say " - Nové verzie server raz denne len hľadá. Inštaluje ich až po kliknutí v konzole."
