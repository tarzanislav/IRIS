# `iris lines` – preklad pre iné programy

Príkaz pre programy, ktoré IRIS volajú (napr. Kometa): zoznam textov v JSON na štandardnom vstupe, preklady v JSON
na štandardnom výstupe v rovnakom poradí. Od verzie 0.6.0.

```
iris lines --models <priečinok> --from <xx> --to <yy> [--beams N | --greedy] [--no-memory] [--no-glossary]
           [--adapter <súbor>]... [--avoid <súbor>] [--core rust [--threads N]]
```

- `--models` – priečinok s modelmi `.iris`. Smer sa pozná podľa konca názvu: `ru-cs.iris`, `opus-mt-en-sk-int8.iris`,
  `opus-mt-tc-big-zle-zlw-ru-cs-int8.iris` (tak, ako sú vo vydaní).
- `--from`, `--to` – dvojpísmenové kódy (ISO 639-1): `ru`, `cs`, `sk`, `en`.
- Bez priameho modelu ide preklad **cez češtinu, potom cez angličtinu** (najkratšia cesta, najviac tri modely):
  ru → sk = ru → cs → sk; ru → en priamo.
- `--beams N` – šírka lúča (predvolene podľa modelu, zvyčajne 4–6; **odporúčané**), `--greedy` = 1 (rýchlejšie, ale
  častejšie stratí zmysel – pozri „Lúč alebo `--greedy`“).
- Použije sa **pamäť prekladov** smeru (`memory-ru-sk.jsonl`) a **slovník mien** každého kroku (`glossary-ru-cs.tsv`,
  `glossary-cs-sk.tsv`) z priečinka údajov IRIS (Windows `%LOCALAPPDATA%\IRIS`, Linux `~/.local/share/IRIS`, macOS
  `~/Library/Application Support/IRIS`, alebo `IRIS_HOME`). `--no-memory` / `--no-glossary` ich vypnú.
- Od 0.6.3 sa z toho istého priečinka použijú aj **pojmy so skloňovaním** (`terms-ru-cs.tsv`, `terms-cs-sk.tsv`);
  `--no-glossary` vypne aj tie.
- `--avoid <súbor>` (od 0.6.3) – **slová, ktorým sa má preklad vyhnúť**; bez tejto voľby sa nevynecháva nič.
- `--core rust` (od 0.6.4, na skúšku) – nové jadro v Ruste: rovnaké preklady rýchlejšie a s menšou pamäťou; riadky prekladá
  súbežne vo viacerých vláknach (`--threads`, inak podľa počítača, najviac 8). Bez voľby prekladá jadro v C#.
- `--adapter <súbor>` (od 0.6.3) – čo sa IRIS naučil z opráv (`iris learn`). Voľba sa môže opakovať, po jednom adaptéri
  na model trasy; ku ktorému patrí, sa pozná podľa SHA-256 modelu. Adaptér, ktorý nepatrí k žiadnemu modelu trasy, je
  chyba. Zapečatený (súkromný) adaptér tento príkaz neotvorí.

## Pojmy so skloňovaním (od 0.6.3)
Na odborné slová, ktoré model prekladá zle a ktoré sa v preklade skloňujú (mená a názvy patria do slovníka mien).
Jeden pojem na riadok: tvary v zdrojovom jazyku, **tabulátor**, tvary v cieľovom jazyku; tvary oddeľuje `|`, `#` začína
poznámku:
```
пульт|пульта|пульту|пультом|пульте	pult|pultu|pultem
руководитель смены|руководителя смены|руководителем смены	vedoucí směny|vedoucího směny|vedoucím směny
```
- Keď je vo vete niektorý zdrojový tvar, preklad musí obsahovať niektorý cieľový tvar. **Pád, číslo a miesto vo vete
  vyberie model** a prispôsobí aj okolité slová („tři chlopně a dvě z nich“ → „tři ventily a dva z nich“).
- Hľadajú sa celé slová, na veľkosti písmen nezáleží. Vypíšte všetky tvary, ktoré sa môžu vyskytnúť – tvar, ktorý
  v zozname nie je, sa nepoužije.
- **RU→SK ide cez češtinu**, preto treba dva súbory: `terms-ru-cs.tsv` a `terms-cs-sk.tsv` (v ňom sú zdrojom české tvary).
- Vety bez pojmov sa nemenia ani nespomalia. Veta, v ktorej model použije správny pojem sám, tiež nie; inak trvá asi
  2–3× dlhšie. Najviac 8 pojmov na vetu.
- Keď sa preklad s pojmom nenájde, ostane preklad modelu. Chybný súbor pojmov je chyba `failed` s číslom riadka.

## Slová, ktorým sa vyhnúť (`--avoid`)
Jedno slovo na riadok: `slovo` platí pre tento tvar, `začiatok*` pre všetky slová, ktoré sa tak začínajú; `#` začína
poznámku. Zoznam platí **pre každý krok trasy** – pri RU→SK doň dajte české aj slovenské tvary. IRIS vlastný zoznam nemá
(vo filme môže byť aj vulgarizmus správny preklad). Neplatí pre vety z pamäte prekladov a mená zo slovníka. Keď sa preklad
bez takého slova nenájde, ostane v ňom – kto to potrebuje mať isté, nech výstup skontroluje.

## Vstup (stdin, UTF-8)
```json
{"lines": ["Добрый вечер.", "Фильм начинается в восемь."]}
```
Stačí aj samotný zoznam `["…", "…"]`. Každá položka je text (aj viac viet; vety, riadky a odseky ostanú na svojom
mieste). Prázdny text sa vráti prázdny.

## Výstup (stdout, UTF-8, jeden riadok)
```json
{"format": 1, "from": "ru", "to": "sk", "route": ["ru-cs", "cs-sk"], "lines": ["Dobrý večer.", "Film sa začína o ôsmej."]}
```
`route` = modely, cez ktoré preklad išiel. Návratový kód 0.

### Pôvod prekladov (`provenance`, od 0.6.4)
Čím preklady vznikli – pre programy, ktoré si ich ukladajú a chcú neskôr vedieť, ktoré sú staré:
```json
"provenance": {"id": "5B1F…", "behaviour": 1, "arithmetic": "a", "iris": "0.6.4", "core": "rust 0.1.0",
  "models": [{"pair": "ru-cs", "name": "Helsinki-NLP/opus-mt-tc-big-zle-zlw", "revision": "e14020b9…", "sha256": "701A…",
              "beams": 4, "adapter": null, "glossary": null, "terms": null}],
  "avoid": null, "memory": null}
```
- **`id` stačí porovnať:** kým je rovnaké, rovnaké vety vyjdú rovnako. Mení sa s modelom, počtom lúčov, adaptérom, slovníkom
  mien, pojmami, `--avoid`, číslom `behaviour` a aritmetikou (`a` = AVX2 + FMA alebo ARM64, `b` = súbory `-compat` bez AVX2,
  ktoré výnimočne zaokrúhlia inak). Nemení ho verzia programu, jadro (C# alebo Rust) ani počet vlákien.
- `behaviour` sa zvýši, len keď rovnaký model s rovnakými nastaveniami môže dať iný text.
- **Pamäť prekladov do `id` nepatrí** – rastie s každou opravou a mení len vety, ktoré v nej sú. Jej SHA-256 je v `memory`.
- Súbory používateľa sú tu len ako SHA-256, bez ciest, názvov a obsahu; `null` = súbor sa nepoužil.

## Priebeh (stderr)
Po každej položke jeden riadok JSON: `{"done": 1, "total": 2}`. Jadro v Ruste prekladá veľa viet naraz, preto je pri ňom `done`
podiel hotovej práce prepočítaný na položky (môže preskočiť číslo); `total` dosiahne až na konci.

## Chyby (stdout)
```json
{"format": 1, "error": {"code": "route", "message": "no model or chain of models translates ru → de (installed: …)"}}
```
| `code` | význam | návratový kód |
|---|---|---|
| `usage` | chýba alebo je zlá voľba (`--models`, `--from`, `--to`) | 2 |
| `input` | vstup nie je JSON alebo položka nie je text | 1 |
| `models` | priečinok modelov neexistuje | 1 |
| `route` | žiadny model ani reťaz modelov pre daný smer | 1 |
| `adapter` | adaptér sa nedá prečítať, nepatrí k modelu trasy alebo sú dva pre jeden model | 1 |
| `avoid` | zoznam `--avoid` sa nedá prečítať | 1 |
| `failed` | iná chyba (poškodený model, súbor…) | 1 |

`format` sa zvýši, len keď sa tvar JSON zmení nekompatibilne.

## Prevádzka (pamäť, zrušenie, súbeh)
- **Pamäť RAM:** RU→SK (oba modely naraz) asi 0,7–0,9 GB pri niekoľkých riadkoch, pri stovkách riadkov v jednom
  volaní narastie a ustáli sa asi na 1,7–1,9 GB (merané na 2 vláknach; s viac vláknami o niečo viac). Počítajte
  s **2 GB voľnej pamäte**. Po skončení procesu sa uvoľní všetko.
- **Zrušenie:** proces sa dá kedykoľvek ukončiť, aj násilne. `iris lines` pamäť prekladov a slovník len číta, nič do nich
  nezapisuje. Výstup sa píše až na konci – po zrušení nie je žiadny, ani čiastočný.
- **Súbeh:** viac procesov naraz nad tou istou pamäťou a slovníkom je v poriadku. Opravu uloženú v inom programe bežiaci
  proces použije od ďalšej vety; slovník mien sa číta raz.
- **Počet riadkov** nie je obmedzený. Odporúčané sú dávky 100–200: zrušenie alebo chyba stojí len jednu dávku.
- Čítajte stdout aj stderr súčasne (inak sa môže zaplniť rúra s priebehom a proces zastane).
- `>>` na začiatku titulku (hovorí iný človek) je obyčajný text (vo verziách 0.6.0 a 0.6.1 sa pri ňom mohol stratiť cieľový jazyk).

Pozn.: `iris lines <obrázok>` bez `--models` ostáva pôvodný príkaz – riadky textu na obrázku (OCR).

## Súbory z vydania 0.6.0
Program: `iris-0.6.0-<systém>` (jeden súbor, netreba .NET) – `win-x64`, `linux-x64`, `linux-arm64`, `osx-arm64`,
`osx-x64`; pre x64 procesory bez AVX2 `win-x64-compat` / `linux-x64-compat` (pomalšie). `iris version` vypíše
verziu a použité vektorové inštrukcie. Modely (int8) do jedného priečinka `--models`, SHA-256 v `SHA256SUMS.txt`:

| Smer | Súbor | Veľkosť | chrF2 FLORES-200 devtest |
|---|---|---|---|
| RU→CS | `opus-mt-tc-big-zle-zlw-ru-cs-int8.iris` | 235 MB | 50,94 |
| RU→EN | `opus-mt-tc-big-zle-en-ru-en-int8.iris` | 234 MB | 62,57 |
| CS→SK | `multislav-bidi-ces-slk-cs-sk-int8.iris` | 204 MB | 57,38 |
| RU→SK | RU→CS + CS→SK (cez češtinu) | – | 51,89 |

Rýchlosť a kvalita na serveri GitHubu (vety FLORES, priemerne ~25 slov; na bežnom PC s AVX2 podobne alebo rýchlejšie):

| Smer | lúč modelu | `--greedy` |
|---|---|---|
| RU→CS | 0,79 s/veta (chrF2 50,94) | 0,37 s/veta (50,19) |
| CS→SK | 0,96 s/veta (57,38) | 0,32 s/veta (57,48) |
| RU→SK | 1,72 s/veta (51,89) | 0,65 s/veta (51,05) |
| RU→EN | 0,54 s/veta (62,57) | 0,21 s/veta (62,45) |

### Lúč alebo `--greedy`
Na písaných vetách FLORES je `--greedy` horší len o necelý bod chrF. **Na hovorenej reči je rozdiel oveľa väčší** –
120 vymyslených hovorených viet (`tools/reference/spoken`, modely z vydania 0.6.0):

| Smer | lúč modelu: chrF2 / zmysel zachovaný | `--greedy`: chrF2 / zmysel zachovaný |
|---|---|---|
| RU→CS | 62,21 / 85 % | 58,09 / 79 % |
| RU→SK | 62,08 / 84 % | 57,48 / 77 % |

(Zmysel sa posudzuje automaticky podľa kľúčových slov – je to hrubý odhad.) Preto:
- **titulky, rozhovory a všetko, čo bude niekto čítať: predvolený lúč**;
- `--greedy` (asi 2,5× rýchlejší) len na rýchly náhľad alebo keď na chybách zmyslu nezáleží.
