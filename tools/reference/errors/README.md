# Kontrastné sady typov chýb

Malé sady **vymyslených** viet, ktoré merajú, či model pozná konkrétny jav (pád po slovese, vid, rod, tykanie…).
chrF celých viet takú chybu takmer nevidí (jedno zlé písmeno v koncovke), preto sa tu model nepýta, čo by preložil,
ale **ktorý z daných prekladov považuje za pravdepodobnejší**: správny, alebo jeden či viac zlých, ktoré sa od
správneho líšia práve jednou chybou daného typu.

Sady slúžia **len na meranie, nikdy na učenie** (ani na výber dát na učenie).

## Súbory

| súbor | smer |
|---|---|
| `errors-ru-cs.tsv` | ruština → čeština |
| `errors-ru-sk.tsv` | ruština → slovenčina (cieľ reťaze ru → cs → sk, pozri nižšie) |
| `errors-cs-sk.tsv` | čeština → slovenčina |
| `errors-en-sk.tsv` | angličtina → slovenčina |
| `errors-en-cs.tsv` | angličtina → čeština |
| `errors-ru-en.tsv` | ruština → angličtina |

Kontrola sád (aj v CI): `python3 -I tools/reference/errors.py check`, počty: `python3 -I tools/reference/errors.py counts`.

## Stĺpce

TSV v UTF-8, prvý riadok je hlavička, oddeľovač je tabulátor:

| stĺpec | obsah |
|---|---|
| `id` | `<pár>-<číslo>`, napr. `ru-cs-007`; jedinečné |
| `type` | typ chyby (zoznam nižšie) |
| `source` | zdrojová veta (pri type `deixa`, `konzistencia`, `oslovenie` často 2–3 vety) |
| `correct` | správny preklad |
| `wrong` | jeden alebo viac zlých prekladov oddelených znakom `\|` (vety samy `\|` neobsahujú) |
| `note` | krátka poznámka po slovensky: aké pravidlo zlý preklad porušuje |

Zlé preklady sú **minimálne páry**: od správneho sa líšia len skúmaným javom, aby rozdiel skóre patril práve jemu.

## Typy chýb a z čoho vychádzajú

| typ | jav | inšpirácia |
|---|---|---|
| `valencia` | sloveso viaže pád alebo predložku inak ako v zdroji (RU благодарить + akuz. → SK ďakovať + dat.; CS jít pro → SK ísť po; CS v pět → SK o piatej) | teória valencie (Tesnière, Helbig; pražský valenčný opis – Panevová) |
| `vid` | výber vidu: zákaz v zápornom rozkaze nedokonavým, dokončený dej dokonavým, budúci čas dokonavých slovies bez „budem“; EN → SK/CS musí vid zvoliť | slovanská aspektológia, kontrastívna gramatika |
| `rod` | rod v minulom čase a v prídavných menách, ktorý zdroj (EN) neukazuje a treba ho vyvodiť z kontextu; zhoda podľa cieľového slova (RU машина ž. → CS/SK auto str.); SK -li v množnom čísle | vynútené kategórie (Jakobson: jazyky sa líšia tým, čo vyjadriť *musia*) |
| `oslovenie` | tykanie/vykanie, ktoré musí byť v krátkom dialógu jednotné | pragmatika zdvorilosti, T/V (Brown – Gilman) |
| `slovosled` | réma (nová informácia) na konci; zbytočné prehadzovanie CS ↔ SK je chyba; poradie príkloniek | aktuálne členenie vetné (Mathesius, Firbas – pražská škola) |
| `glosar` | pojem z glosára v rôznych pádoch a nie jeho synonymum (pult, vedúci zmeny, štartovacia rampa, spojenie, ventil – ako v `../spoken/terms-*.tsv`) | terminologická konzistencia |
| `deixa` | zámená a zhoda cez hranicu vety, keď sa rod v cieľovom jazyku líši (RU тетрадь ž. → CS sešit m.); EN *it* | kontextové sady Voita a kol. (2019) a ContraPro (Müller a kol., 2018) |
| `konzistencia` | ten istý pojem v dvoch vetách rovnakým slovom, bez striedania synoným | lexikálna kohézia (Halliday – Hasan; Voita a kol., 2019) |
| `falosni-priatelia` | medzijazykové homonymá: CS pokoj = SK izba, CS stávka = SK štrajk, CS chudý = SK chudobný; RU позор = hanba, RU неделя = týždeň; RU фамилия = surname | kontrastívna lexikológia |
| `cisla-zapor-mena` | čísla, časy, dátumy, oddeľovače tisícov a desatín, zápor (aj dvojitý), mená osôb a miest sa musia zachovať | bežné chyby neurónových prekladačov |

Postup merania kontrastnými pármi zaviedol Sennrich (2017, LingEval97); táto sada ho preberá ako myšlienku, nie dáta.

## Počty

| typ | ru-cs | ru-sk | cs-sk | en-sk | en-cs | ru-en | spolu |
|---|---|---|---|---|---|---|---|
| valencia | 6 | 6 | 5 | 5 | 5 | – | 27 |
| vid | 5 | 5 | – | 6 | 5 | 4 | 25 |
| rod | 4 | 4 | 2 | 10 | 8 | – | 28 |
| oslovenie | 4 | 3 | 3 | 6 | 6 | – | 22 |
| slovosled | 6 | 4 | 8 | 3 | 3 | – | 24 |
| glosar | 7 | 5 | 7 | 3 | 3 | – | 25 |
| deixa | 4 | 3 | – | 6 | 5 | 4 | 22 |
| konzistencia | 5 | 4 | 5 | 4 | 4 | 3 | 25 |
| falosni-priatelia | 7 | 5 | 12 | – | – | 5 | 29 |
| cisla-zapor-mena | 5 | 5 | 5 | 5 | 4 | 5 | 29 |
| spolu | 53 | 44 | 47 | 48 | 43 | 21 | 256 |

„–“ = typ sa v páre neprejavuje (CS a SK majú rovnaký vid aj rody zámen; angličtina nemá tykanie, rod ani pády).
Jedna položka je pri malom type 4–5 %: výsledky berte ako smer, nie ako bránu.

### Čo ktorý typ naozaj meria (po jazykovej kontrole)

- `glosar`: holý model bez glosára. Varianty s chybným **pádom** pojmu merajú tvaroslovie; varianty so **synonymom**
  (šéf, konzola, klapka…) merajú len zvyk modelu – zmysel majú až pri meraní so zapnutým glosárom.
- `konzistencia`: skóre je súčet bez normalizácie dĺžkou, takže dlhšie alebo zriedkavejšie synonymum prehrá aj bez
  ohľadu na konzistenciu. Nové položky preto písať s rovnako častými synonymami a zrkadlovo (A…A × A…B aj B…B × B…A).
- `slovosled`: zlé varianty sú gramaticky správne vety; typ meria, či model drží poradie zo zdroja – je to mäkký test.
- `rod`: položky so slovenským -li v množnom čísle minulého času (nikdy -ly) merajú pravopis, nie rod.

**Jazyková kontrola 31. 12. 2026** (nezávislý posudok): 240 položiek bez výhrad, 16 opravených (zlý variant bol prijateľný
preklad, nebol to minimálny pár alebo testoval iný jav), 1 vyradená (nepravý falošný priateľ).

## Vyhodnotenie: `iris contrast`

```
iris contrast <model.iris> tools/reference/errors/errors-ru-cs.tsv [--int8] [--adapter file] [--show]
```

1. Pre každú položku model **vynúteným dekódovaním** (forced decoding) ohodnotí správny aj každý zlý preklad:
   skóre = súčet log-pravdepodobností tokenov prekladu po zdrojovej vete, koniec vety započítaný
   (`Translator.TargetLogProbability` v C# jadre; holý model bez pamäte, glosára a dĺžkovej penalizácie).
2. Položka **prejde**, keď má správny preklad skóre ostro vyššie ako najlepší zlý (remíza neprejde).
3. Výpis: prejdené/všetky a percentá za každý typ a spolu; `--show` vypíše neúspešné položky s oboma skóre.

Súčet bez normalizácie dĺžkou je zámer: zlé varianty majú takmer rovnakú dĺžku ako správny, takže rozdiel nesie skúmaný
jav. Kde je zlý variant kratší (napr. vypustené meno), model mierne zvýhodní kratší – taká položka je o to prísnejšia.

Skóre počíta C# jadro; Rust jadro (native/) vynútené dekódovanie nemá a tu ho netreba – je to meranie, nie preklad.
Zhodu so skóre učenia overuje test `ContrastTests.ForcedDecodingGivesWhatLearningComputes`.

### Reťaz ru → cs → sk

Kontrastné skóre sa dá počítať len jedným modelom. `errors-ru-sk.tsv` sa preto meria priamym modelom ru → sk, ak je
k dispozícii; reťaz ru → cs → sk takto merať nejde (medzikrok je až preklad). Pre reťaz poslúžia `errors-ru-cs.tsv`
(prvý krok) a `errors-cs-sk.tsv` (druhý krok), prípadne preklad sady ru-sk cez `iris lines` a porovnanie, či výstup
obsahuje správny alebo zlý tvar.

## Licencia a pôvod

Všetky vety vymyslel autor sady pre IRIS – nič nepochádza z korpusu, knihy, filmu, titulkov, dabingu ani z iného
prekladača; mená sú bežné krstné mená, nie skutoční ľudia. Je to vlastné dielo pod licenciou repozitára
(**Apache-2.0**, pozri `LICENSE`).
