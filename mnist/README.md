# MNIST with FreeANE

Run from `~/ane/mnist` with Python 3 and NumPy (tested with 2.4.4):

```sh
../.venv/bin/python train.py cpu
../.venv/bin/python train.py hybrid --check-only
../.venv/bin/python train.py forward
../.venv/bin/python train.py hybrid
```

The first run downloads the four original MNIST IDX archives from Google's
cvdf-datasets mirror into ignored `data/`. SHA-256 checks cover cached files too.
CPU runs without FreeANE. ANE modes require device access and load
`~/freeane/.ci/shared/libfreeane.so` via ctypes (override with `--lib PATH`).
They acquire an exclusive flock on `~/ane.lock` before opening the device and
release it after closing. Do not wrap the commands in another lock on that file.
Device failures abort the run.

## Protocol

- Pixels divided by 255; 784 → 256 → 10 dense layers with biases, tanh-approximate
  GELU, stable softmax cross-entropy. Gaussian weights with variance 2/fan-in,
  zero biases. Adam with learning rate 0.001, betas (0.9, 0.999), epsilon 1e-8.
- NumPy default_rng (`--seed 42`) drives initialization and fresh permutations
  of all 60,000 training examples. Drop the final 96 per epoch: 468 batches of
  128 × 5 epochs = 2,340 updates. Use `--epochs 1` for a short run.
  Loss is the epoch mean before updates. Test accuracy uses all 10,000 images
  after each epoch. OpenBLAS is limited to one thread.
- `cpu` uses NumPy FP32. `forward` sends both dense products to FreeANE.
  `hybrid` adds the hidden activation gradient and both weight gradients.
  Each call computes X @ W.T using FP32 input/output and a binary16 right
  operand via `freeane_matmul`. Biases, GELU, loss, reductions, FP32 master
  parameters and Adam stay on CPU. Both ANE modes evaluate using ANE.
- Before training, compare first-batch logits and all four gradients against
  the same implementation using CPU products (relative L2 < 1% per tensor),
  and loss (relative tolerance 0.5%). This checks backend agreement, not an
  independent derivation of the gradients. `--check-only` stops here.
- Wall-clock training includes shuffling, data selection, conversions, weight
  preparation, device calls and optimizer updates. Loading, lock wait, device
  setup, correctness check and evaluation are excluded. Evaluation timing and
  `freeane_submissions` deltas are reported separately.

## Local results (seed 42)

| Mode | Epoch 5 loss | Test | Train s | ms/update | Train submissions | Eval s | Eval submissions |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 0.048061 | 97.98% | 4.312 | 1.843 | 0 | 0.283 | 0 |
| forward | 0.048063 | 97.98% | 5.035 | 2.152 | 4,680 | 0.273 | 790 |
| hybrid | 0.048063 | 97.98% | 5.402 | 2.309 | 11,700 | 0.269 | 790 |

Both ANE checks had maximum relative L2 error 0.000478 (logits), with 2 and
5 check submissions respectively. Two CPU runs matched at printed precision
for every epoch's loss and accuracy; training took 4.537 and 4.312 seconds.
Each ANE timing is a single run. CPU was fastest for this small model with
synchronous calls and per-call weight preparation. Timings depend on host load.
