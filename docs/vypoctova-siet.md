# IRIS – výpočtová sieť

Počítače vo voľnom čase spoločne učia čítačku textu (OCR). Každý sa učí na vlastných riadkoch, ktoré si sám nakreslí.
Server po každom kole spriemeruje, čo sa naučili, do jedného modelu. Všetko je vlastný kód IRIS v čistom .NET, bez
Pythonu a bez cudzích knižníc.

## Časti
| Časť | Kde beží | Čo robí |
|---|---|---|
| **Koordinačný server** `iris-hub` | Linux so systemd | drží model, otvára kolá, ukladá model po každom kole |
| **Uzol** `iris-agent` | služba Windows „IRIS-Lab“ | učí sa a výsledok pošle serveru; ustúpi, keď počítač niekto potrebuje |
| **Konzola** `iris-console` | Windows správcu | prehľad, nastavenia, rozvrhy, aktualizácie, zápis uzlov |

Uzol neotvára žiadny port, sám sa pripája na server. Vykoná len pevné príkazy (pozastaviť, pokračovať, vypnúť,
reštartovať, zistiť stav, aktualizovať, odinštalovať), nikdy nie cudzí program ani skript.

## Zabezpečenie (od 0.7.0)
- **Každý uzol má vlastný kľúč.** Dostane ho pri zápise: server mu vytvorí **prvotný kľúč** (malý súbor `<uzol>.prvotny`
  alebo kód na vloženie), ktorý platí na jedno použitie a najviac 24 hodín. Pri prvom spojení ho server vymení za trvalý.
- **Každá konzola má vlastný kľúč.** Dá sa zrušiť bez zmeny ostatných.
- **Spojenie je šifrované** (AES-256-GCM), pre každý smer iným kľúčom. Zmenená, opakovaná alebo vynechaná správa ho ukončí.
- **Stropy pre každý uzol** na množstvo a veľkosť správ a na podiel v modeli.
- **Vypnutie, reštart a odinštalovanie** sa v konzole potvrdzuje.
- **Vydania majú dva podpisy naraz** (ECDSA P-384 a SLH-DSA-SHA2-128s) nad zoznamom všetkých súborov. Platia, len ak sedia
  oba. Podpisuje vlastník mimo GitHubu, nástroje sú v `tools/podpis`.
- **Nič sa neinštaluje samo.** Server v pracovný deň doobeda zistí, či je nová verzia. Nainštaluje ju až po kliknutí v konzole a uzly
  aktualizuje postupne: najprv vybrané, ostatné po ďalšom kliknutí.

## Server
Jeden program a jeho služby systemd. Beží pod vlastným používateľom `iris-hub` bez prihlásenia, nie ako root. V systéme
nemení nič iné (Samba a zdieľané priečinky ostávajú), z internetu neinštaluje nič okrem písiem, ak o ne požiadaš.
Firewall upraví, len keď beží `ufw`: jedno pravidlo pre port 47620. **Port patrí len do vnútornej siete.**

### Inštalácia
Z vydania stiahni `iris-hub-<verzia>-linux.tar.gz`, rozbaľ do prázdneho priečinka a ako root spusti:
```
bash install.sh
```
| Voľba | Význam |
|---|---|
| `--backup <priečinok>` | kópia modelu po každom kole; do existujúceho priečinka dostane server len právo zapisovať (ACL) |
| `--start <iris-ocr-train.iris>` | model, od ktorého sa začne (je vo vydaní); bez neho sa učí od nuly |
| `--fonts` | voľné písma Debianu, s ktorými server meria chybovosť čítania |
| `--port N` | iný port |
| `--options "…"` | ďalšie nastavenia, napr. `"--round 10"` |
| `--restore <archív>` | späť k stavu pred prechodom na 0.7.0 |

- Program je v `/opt/iris-hub`, údaje v `/var/lib/iris-hub`, programy pre uzly v `/var/lib/iris-hub-updates` (zapisuje doň
  len root), nastavenia v `/etc/default/iris-hub`.
- **Opätovné spustenie** vymení program a nechá údaje, nastavenia aj kľúče. Prerušenú inštaláciu dokončí.
- **Balík over pred spustením,** lebo beží ako root: podpis vydania over na svojom PC (`tools/podpis`) a súčet archívu
  porovnaj na serveri príkazom `sha256sum`. Až potom ho rozbaľ.
- **Prechod zo staršej verzie:** skript najprv uloží celý starý stav do `/root/iris-hub-pred-0.7.0-….tar`. Model, história,
  nastavenia a rozvrhy ostanú, konzoly dostanú nové kľúče a uzly sa zapíšu znova.
- **Odstránenie:** `bash /opt/iris-hub/uninstall.sh`, aj s údajmi `--purge`.
- **Denník:** v konzole na stránke Server alebo `journalctl -u iris-hub -f`.
- Po zmene `/etc/default/iris-hub` spusti `systemctl restart iris-hub`.

### Kľúče
```
iris-hub enroll start [--hours 24] [--out <priečinok>]   prvotný kľúč pre každý známy nezapísaný uzol
iris-hub enroll add <uzol>       prvotný kľúč pre jeden uzol
iris-hub enroll show <uzol>      jeho kód na vloženie
iris-hub enroll list             zapísané a nezapísané uzly
iris-hub enroll release <uzol>   zruší kľúč uzla; meno sa dá zapísať znova
iris-hub enroll stop             zruší nepoužité prvotné kľúče
iris-hub console-key add|remove <konzola>, console-key list
```
Program je `/opt/iris-hub/iris-hub`. Kľúče neposielaj poštou, cez GitHub ani cez zdieľaný priečinok.

**Rozdanie prvotných kľúčov:** `enroll start --out` vytvorí pre každý uzol jeden súbor. Priečinok si prenes na svoje PC
(SFTP), ku každému balíku pridaj len súbor toho uzla a po zápise všetko zmaž. Kľúč platí 24 hodín. Na konci porovnaj
`enroll list` s počtom uzlov, ktoré si inštaloval, a zavolaj `enroll stop`.

## Uzol
Balík `iris-agent-<verzia>-win-x64.zip` z vydania je pre všetky uzly rovnaký a **nie je v ňom žiadny kľúč**. Pridaj doň
`server.txt` s adresou servera (jeden riadok) a súbor `.prvotny` **len toho jedného uzla**. Potom dvakrát klikni na
`INSTALUJ.cmd` a potvrď práva správcu. Zelené okno HOTOVO znamená, že uzol je zapísaný a pripojený, červené CHYBA povie
dôvod. Bez okna: `INSTALUJ.cmd /ticho`. Podrobnosti sú v `CITAJMA.txt`.

- **Balík patrí na disk toho počítača,** napríklad na plochu. Nespúšťaj ho zo sieťovej jednotky a nenechávaj ho tam, kam
  píšu bežní používatelia. Po inštalácii ho zmaž.
- Program je v `Program Files\IRIS Lab`, nastavenia, kľúč a denník `agent.log` v `ProgramData\IRIS Lab`. Ten otvorí len
  systém a správcovia.
- Inštalácia vypne rýchle spustenie Windows a povolí budenie po sieti.
- **Odinštalovanie:** konzola → Servis, alebo `iris-agent.exe uninstall` ako správca.
- **Skúška bez servera:** `iris-agent.exe test --minutes 10` ukáže vyťaženie, pamäť a riadky za sekundu. Záťaž menia
  `--duty` (podiel času), `--cores` (podiel jadier) a `--eco no` (bez úsporného režimu Windows).

### Ako sa učenie správa k počítaču
- Ustúpi, keď iné programy berú viac ako 35 % procesora, a beží s nižšou prioritou.
- Predvolene pracuje polovicu času na polovici jadier v úspornom režime Windows.
- Teplotu číta z výkonnostných počítadiel Windows, ak ju doska ponúka. Žiadny ovládač neinštaluje.

## Konzola
Balík `iris-console-<verzia>-win-x64.zip`: dvojklik na `INSTALUJ-KONZOLU.cmd`, vyber súbor s kľúčom konzoly. Nastavenia zo
staršej verzie ostanú.

- **Server:** stav, verzia, hľadanie a inštalácia novej verzie, model z vydania, reštart, denník.
- **Servis:** zápis uzlov, aktualizácie, diagnostika (pamäť agenta a počítača, programy s najväčšou pamäťou – len názvy
  a veľkosti), odinštalovanie.
- **Rozvrhy učenia:** kedy sa ktorý uzol učí. Rozvrh je týždeň s časmi od–do. Bežný rozvrh platí pre všetky uzly, skupinu
  alebo jeden uzol, užší vyhráva. **Obdobie** dočasne použije iný rozvrh a vždy má koniec (najviac 120 dní). **Učiť hneď
  do…** spustí učenie hneď. Časy sú časy servera.
- **Budenie a vypínanie:** server uzol na začiatku jeho času zobudí (Wake-on-LAN) a na konci vypne len tie, ktoré sám
  zobudil. Vypnúť sa dá voľbou `--wake no`.
- **Testovací režim:** zvolené uzly sa na 10 minút až 2 hodiny učia so zvolenou záťažou.
- **Sieť:** prehľadá len vlastnú sieť servera (ping, názov, karta). Porty neskúša.

### Pohyblivá záťaž
Uzol si sám hľadá záťaž medzi spodnou a hornou hranicou, pri ktorej naučí najviac riadkov. Keď je pokojný, každé
2 minúty pridá osminu rozsahu. Pri námahe, cudzej záťaži, teple alebo človeku pri počítači hneď uberie polovicu
pridaného. Ak vyššia záťaž naučí menej, vráti sa a 2 hodiny ju neskúša.

### Efektivita
Podiel uzlov a skupín na učení za 1 až 60 dní: riadky, hodiny, rýchlosť, záťaž a ustúpenia. Tabuľku pre Excel uloží
**Uložiť denník efektivity…** – bez adries.

## Učenie a model
- **Kolo** trvá predvolene 10 minút. Server potom spriemeruje výsledky podľa množstva práce.
- **Priemer modelu** (asi posledných 10 verzií) vyrovnáva šum kôl. Každých 6 kôl sa meria chybovosť (CER) modelu aj
  priemeru a najlepší model sa odloží (`iris-ocr-best.iris`).
- **Plán učenia:** rýchlosť klesá po kosínuse. Automatický plán po skončení porovná výsledok s najlepším a začne ďalší:
  pri zlepšení podobne rýchly, bez zlepšenia pomalší a dlhší. Pri najnižšej rýchlosti hlási **nasýtené**; ďalší pokrok
  potom prinesú nové dáta alebo väčší model.
- **Súbory v údajoch:** `lab-model.iris` (model), `iris-ocr.iris` (čítačka pre IRIS), `rounds.jsonl` (kolá),
  `schedules.json` (rozvrhy a obdobia), `efficiency.jsonl` (efektivita), `plans.jsonl` (plány).
- **Denná kópia modelu** (`lab-model-day-RRRR-MM-DD.iris`) vznikne pred prvým kolom dňa a drží sa 7 dní.
- **Súkromné údaje** sa v sieti nikdy neučia. Server odmietne model, ktorý z nich vznikol (`docs/trezor.md`).

## Keď sa niečo stratí alebo pokazí
Príkazy na serveri spúšťaj ako root.

| Stalo sa | Urob |
|---|---|
| **Pokazený PC s podpisovými kľúčmi** | na novom PC `KLUCE-OBNOVA.bat` so zálohou hlavného páru |
| **Stratená záloha alebo USB so záložným párom** | podpisuj ďalej hlavným párom a v ďalšom vydaní vymeň kľúče |
| **Únik hlavného páru alebo hesla** | hneď priprav vydanie s novými kľúčmi, podpíš ho **záložným párom** a nainštaluj všade. Dovtedy v konzole nič neinštaluj. Starý hlavný pár už nepoužívaj |
| **Únik alebo strata oboch párov** | nové kľúče a nová inštalácia servera, konzol aj uzlov |
| **Únik kľúča konzoly** | `iris-hub console-key remove <konzola>`, potom `add`. Hlavná konzola: zmaž `/var/lib/iris-hub/console.key` a spusti `iris-hub keys --folder /var/lib/iris-hub`. Starý kľúč prestane platiť hneď |
| **Ukradnutý uzol alebo únik jeho kľúča** | `iris-hub enroll release <uzol>`. Ostatných sa to netýka |
| **Zničený server** | nová inštalácia s `--start` a modelom z `--backup` (alebo z vydania), nové kľúče konzol, všetky uzly zapísať znova |
| **Pokazený model** | návrat k dennej kópii (nižšie) |

**Návrat k dennej kópii modelu:**
```
ls /var/lib/iris-hub/lab-model-day-*.iris
systemctl stop iris-hub
install -m 0644 /var/lib/iris-hub/lab-model-day-RRRR-MM-DD.iris /var/lib/iris-hub-updates/start-model.iris
systemctl start iris-hub
```
Doterajší model ostane vedľa ako `lab-model-before-….iris`. Nečitateľnú kópiu server odmietne a nechá model, aký je.

**Po návrate na starú verziu** (`install.sh --restore`) sa uzly a konzoly so staršou verziou pripoja samy. Tie, ktoré už majú
0.7.0, sa k nej nepripoja. Po oprave spusti `install.sh` znova: konzoly dostanú nové kľúče a aj uzly s 0.7.0 treba zapísať
znova (`enroll add <uzol>` a balík s novým prvotným kľúčom).
