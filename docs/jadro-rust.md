# Prekladové jadro v Ruste (`native/`)

IRIS má mať jedno prekladové jadro, ktoré používa aj Kometa. Toto je jeho základ v Ruste. **Zatiaľ je na
skúšku** – IRIS prekladá jadrom v C# (`src/Iris.Core`), ktoré je vzorom, kým nové jadro nesplní všetky brány. Aplikácia,
výpočtová sieť, učenie a čítanie z obrázkov ostávajú v C#.

## Zásady
- **Len štandardná knižnica Rustu**, žiadne crates – ani na zostavenie, ani na testy (kontroluje to CI).
- **Rovnaké preklady ako C#, na bit:** tie isté výpočty v tom istom poradí. Zlaté súbory v `native/testdata` sú zmrazené.
- Jadro súbory modelov aj údaje používateľa (pamäť, slovník, pojmy) len číta, nič nezapisuje a nejde na sieť.
- Cudzie časti (e^x z .NET podľa AMD, triedy znakov Unicode) sú v `native/NOTICE.txt`.

## Brány
| Brána | Stav |
|---|---|
| Žiadne crates, licencie v NOTICE | splnená, stráži ju CI |
| Rovnaký text ako C# na skutočných balíkoch, aj bez AVX2 | splnená pre RU→CS a RU→SK (úloha **C# and Rust**) |
| Rovnaké skóre ako C# na bit | splnená na malých aj skutočných balíkoch RU→CS a CS→SK (`iris check-core`, úloha **Scores to the bit**) |
| Čas ≤ C# | splnená na všetkých systémoch (0,24–0,60 ×), stráži ju CI |
| Pamäť najviac „veľkosť modelov trasy + 150 MB“ pri 4 vláknach (vlastník, 30. 12.) | splnená, stráži ju CI |
| Pojmy, `--avoid`, adaptér, pamäť prekladov a slovník mien ako v C# | splnená, CI ich porovnáva naraz na skutočných balíkoch (`--search wishes`) |
| Rozhranie C a prepínač v `iris` | hotové: `iris lines --core rust`, obe jadrá sú v jednom natívnom súbore |
| Záznam pôvodu prekladov, prepnutie predvoleného jadra | chýba |

Prvé meranie (120 hovorených viet, 2 vlákna, ten istý stroj, IRIS 0.6.3 → Rust):

| Smer | Hľadanie | Čas | Pamäť |
|---|---|---|---|
| RU→CS | lúč | 73,6 → 43,3 s | 785 → 289 MB |
| RU→CS | greedy | 28,0 → 10,9 s | 637 → 323 MB |
| RU→SK | lúč | 130,6 → 86,7 s | 1 693 → 528 MB |
| RU→SK | greedy | 53,6 → 16,1 s | 1 106 → 551 MB |

Všetkých 480 riadkov bolo rovnakých. Bez AVX2 (cesta `b`, SSE2) proti `-compat`: 30 viet RU→CS lúčom 39,5 → 20,6 s, text rovnaký.

**Pamäť.** Samotné váhy RU→CS majú 230 MB a pod ne sa nedá ísť. C# potrebuje na rôznych strojoch 341 až 927 MB na ten istý
preklad (rozhoduje, kedy sa spustí zberač pamäte), takže podiel k nemu na niektorých strojoch splniť nemožno. Jadro v Ruste
potrebuje všade takmer rovnako: veľkosť balíkov trasy a desiatky MB navyše. CI preto stráži, aby nad veľkosť balíkov neprišlo
viac než 150 MB. Je to len poplach pre vývoj, program sa ním neobmedzuje; viac vlákien pamäť trochu zvyšuje.

**Veľa viet naraz.** Najviac času berie čítanie váh z pamäte: na každý krok 151 miliónov váh. Jadro preto počíta 32 hypotéz
vedľa seba (pri lúči 4 je to 8 viet) a každý prečítaný riadok váh použije pre všetky. Keď sa veta skončí, na jej miesto hneď
nastúpi ďalšia. Vlákna si delia túto spoločnú prácu, nečítajú každé tie isté váhy zvlášť. Pri málo hypotézach (jedna veta)
si jadro váhy vyžiada z pamäte o kúsok vopred. Preklad ani skóre vety sa tým nemenia, na bit; strážia to testy.

Merané po tejto zmene (120 viet, 2 vlákna, IRIS 0.6.3 → Rust): RU→SK lúčom 153,8 → 74,1 s, greedy 63,1 → 19,0 s; pamäť
1 512 → 554 MB a 1 105 → 543 MB. Zoznam RU→CS lúčom je asi 2× rýchlejší než v prvej verzii jadra v Ruste. Predvolene počíta
najviac 8 vlákien.

## Použitie
- **`iris lines --core rust`** (`--threads N`): tie isté voľby, súbory a odpoveď ako bez neho; riadky sa prekladajú súbežne.
  Predvolené je `--core csharp`. `iris version` povie, či program nové jadro má.
- **C# (`RustCore`):** `RustCore.Open(...)`, `Translate(...)` s priebehom a zrušením; knižnica `iris_core` musí byť pri programe.
- **Iné jazyky:** rozhranie C v `native/include/iris_core.h` – otvoriť trasu, preložiť zoznam textov, zavrieť; požiadavky a
  odpovede sú JSON. Kým je verzia 0.x, môže sa meniť. Kometa použije jadro priamo ako balík Rustu.

## Skúšky
```sh
cd native
cargo test                                   # zlaté súbory jadra v C#
IRIS_CORE_KERNELS=b cargo test --release     # výpočty ako bez AVX2 (a = AVX2/NEON, b, ref = bez vektorov)
cargo build --release --examples
cd .. && bash tools/native/packs.sh linux-x64 out/compare
python3 tools/native/compare.py --iris out/compare/iris --native native/target/release/examples/lines --models out/compare/models
```

## Pôvod
Prvú verziu tvorí prekladač [Komety](https://github.com/tarzanislav/kometa) (commit `27f2026`, ten istý autor, so
súhlasom prevzatý pod Apache-2.0), ktorý bol prepisom jadra IRIS 0.6.2. V IRIS dostal anglické názvy, vlastné čítanie JSON
a vlastné SHA-256 namiesto troch crates. Ďalej sa vyvíja len tu; Kometa preberá pevnú verziu.
