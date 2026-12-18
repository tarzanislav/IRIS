# `iris lines` – preklad pre iné programy

Príkaz pre programy, ktoré IRIS volajú (napr. Kometa): zoznam textov v JSON na štandardnom vstupe, preklady v JSON
na štandardnom výstupe v rovnakom poradí. Od verzie 0.6.0.

```
iris lines --models <priečinok> --from <xx> --to <yy> [--beams N | --greedy] [--no-memory] [--no-glossary]
```

- `--models` – priečinok s modelmi `.iris`. Smer sa pozná podľa konca názvu: `ru-cs.iris`, `opus-mt-en-sk-int8.iris`,
  `opus-mt-tc-big-zle-zlw-ru-cs-int8.iris` (tak, ako sú vo vydaní).
- `--from`, `--to` – dvojpísmenové kódy (ISO 639-1): `ru`, `cs`, `sk`, `en`.
- Bez priameho modelu ide preklad **cez češtinu, potom cez angličtinu** (najkratšia cesta, najviac tri modely):
  ru → sk = ru → cs → sk; ru → en priamo.
- `--beams N` – šírka lúča (predvolene podľa modelu, zvyčajne 4–6), `--greedy` = 1 (rýchlejšie).
- Použije sa **pamäť prekladov** smeru (`memory-ru-sk.jsonl`) a **slovník mien** každého kroku (`glossary-ru-cs.tsv`,
  `glossary-cs-sk.tsv`) z priečinka údajov IRIS (Windows `%LOCALAPPDATA%\IRIS`, Linux `~/.local/share/IRIS`, macOS
  `~/Library/Application Support/IRIS`, alebo `IRIS_HOME`). `--no-memory` / `--no-glossary` ich vypnú.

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

## Priebeh (stderr)
Po každej položke jeden riadok JSON: `{"done": 1, "total": 2}`.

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
| `failed` | iná chyba (poškodený model, súbor…) | 1 |

`format` sa zvýši, len keď sa tvar JSON zmení nekompatibilne.

Pozn.: `iris lines <obrázok>` bez `--models` ostáva pôvodný príkaz – riadky textu na obrázku (OCR).
