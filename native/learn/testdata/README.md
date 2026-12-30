# Golden files of the learning

What the **C# code of IRIS** (`src/Iris.Vision/Training`, version 0.6.3) computes for a small invented line reader (height 8,
blocks 8, 16, 16, features 11, one LSTM layer of 3); the tests of `native/learn` must give the same. They are **frozen**: never
regenerate them to make a test pass. All numbers in them are random.

| file | content |
|---|---|
| `start.iris` | a learning file (`iris-ocr-train`) with weights, moments and state: `OcrFiles.SaveTraining` |
| `reader.iris` | the finished reader from it (`iris-ocr`): `OcrFiles.SaveReader` |
| `maps.iris` | a picture of three lines (`ink`, widths in the config), the output of the last convolution in use (`read`), of every convolution in learning (`output.N`), the gradient given to the last one (`gradient`), the gradients of the inputs (`input.N`), the moved statistics (`moved.…`) and the gradient of every parameter (`g.…`; those of the LSTM and of the output layer are random) |
| `after.iris` | the learning file after two steps of `AdamW` with that gradient: clipped to 0.5 before each (the norms are in the config of `maps.iris`), rate 1e-3 |

They were made once by a program outside of the repository that calls `ConvLayer`, `AdamW` and `OcrFiles` in this order (one
thread, AVX2). The same comparison with a real learning file: the program writes the four files from it into a folder, then
`IRIS_LEARN_GOLDEN=<folder> cargo test --release -- --ignored real`.
