# Golden files of the core

Small models and the results of the **C# core of IRIS 0.6.2** for them; the tests of `native/` must give the same. They
are **frozen**: a lasting pattern of what both cores have to compute. Never regenerate them to make a test pass. They
were taken over from Kometa (commit 27f2026) byte for byte, so their keys are in Slovak; their generator is there, in
`jadro/testdata/preklad/generator`. Everything in them is invented or random.

| file | content |
|---|---|
| `tokenizer/*.model`, `expected.json` | small SentencePiece models (NFKC, byte fallback, user-defined pieces) and the pieces of the real SentencePiece for 167 texts × 3 models (also in `tests/Iris.Tests/testdata/tokenizer`) |
| `mala-int8.iris`, `mala-f32.iris` | random Marian models: int8, relu, label `>>slk<<`, renormalize; float32, swish, no label |
| `modely.json`, `konfig.json` | what C# reads from the models; 40 good and damaged settings and whether C# takes them |
| `marian.json`, `vety.json`, `znaky.json` | Marian tokenizer; split into sentences; classes of characters of .NET |
| `preklady.json` | translations of the small models: greedy and beam, scores, logits of the first step |
| `jadra-a.json`, `jadra-b.json` | the kernels with AVX2 + FMA (arithmetic A) and without AVX2 (arithmetic B) |
| `skutocne.json` | tokenization of three real packs of the 0.6.2 release (a test run by hand) |
