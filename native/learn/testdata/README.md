# Test data of iris-learn

Results of the C# learning (`src/Iris.Vision/Training`) that the Rust one has to repeat. All numbers are random, nothing
comes from any text or picture. A file is a row of arrays: a count (u32) and the values (f32), little-endian.

- `lstm.bin` – `LstmLayer` on 14 lines: inputs, hidden size and frames of the lines; the weights of the forward and the
  backward direction (input weight, hidden weight, input bias, hidden bias of each); the input; the gradient of the output;
  then the results: gradients of the weights in the same order, gradient of the input, output.
- `ctc.bin` – `Ctc.Loss` with scale 0.25: the number of classes, then for each of 4 lines (one without a text, one with many
  repeats) the labels, the logits, the loss and the gradient.

Made once by a small console program with the assembly name `Iris.Tests` (so it sees the internal classes), one thread,
AVX2 + FMA, `new Random(7)` and `new Random(8)`; it is not kept.
