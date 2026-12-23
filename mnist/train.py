"""MNIST MLP benchmark. See README.md for the timing protocol."""
import argparse
import ctypes as ct
import fcntl
import gzip
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

BATCH = 128
HASHES = {
    'train-images-idx3': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    'train-labels-idx1': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
    't10k-images-idx3': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6',
}


def load(name):
    path = Path(__file__).resolve().parent / 'data' / (name + '-ubyte.gz')
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen('https://storage.googleapis.com/cvdf-datasets/mnist/' + path.name,
                     timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f'Bad checksum: {path}')
    if not path.exists():
        path.write_bytes(data)
    raw = gzip.decompress(data)
    if 'labels' in name:
        return np.frombuffer(raw, np.uint8, offset=8)
    return np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 784).astype(np.float32) / 255


@contextmanager
def device(path):
    lib = ct.CDLL(str(path.expanduser()))
    ptr = ct.c_void_p
    lib.freeane_open.argtypes = []
    lib.freeane_open.restype = ptr
    lib.freeane_close.argtypes = [ptr]
    lib.freeane_close.restype = None
    lib.freeane_submissions.argtypes = [ptr]
    lib.freeane_submissions.restype = ct.c_uint64
    lib.freeane_matmul.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_int, ptr, ptr, ptr]
    lib.freeane_matmul.restype = ct.c_int
    with (Path.home() / 'ane.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dev = lib.freeane_open()
        if not dev:
            raise RuntimeError('freeane_open failed')

        def multiply(x, w):
            m, k = x.shape
            n, width = w.shape
            if width != k:
                raise ValueError((x.shape, w.shape))
            x = np.ascontiguousarray(x, dtype=np.float32)
            w = np.ascontiguousarray(w, dtype=np.float16)
            out = np.empty((m, n), np.float32)
            if not lib.freeane_matmul(dev, m, n, k, x.ctypes.data, w.ctypes.data, out.ctypes.data):
                raise RuntimeError(f'freeane_matmul failed: {m=} {n=} {k=}')
            return out

        try:
            yield multiply, lambda: lib.freeane_submissions(dev)
        finally:
            lib.freeane_close(dev)


def cpu(x, w):
    return x @ w.T


def forward(x, params, mm):
    w, b, v, c = params
    z = mm(x, w) + b
    t = np.tanh(0.79788456 * z * (1 + 0.044715 * z * z))
    h = 0.5 * z * (1 + t)
    return mm(h, v) + c, (z, t, h)


def batch(x, y, params, fwd, back):
    logits, (z, t, h) = forward(x, params, fwd)
    shifted = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(shifted)
    sums = prob.sum(axis=1, keepdims=True)
    target = (np.arange(len(y)), y)
    loss = (np.log(sums[:, 0]) - shifted[target]).mean()
    prob /= sums
    prob[target] -= 1
    # Defer averaging until after matmuls to preserve gradient precision.
    dh = back(prob, params[2].T)
    dz = dh * 0.5 * (1 + t + z * (1 - t*t) * 0.79788456 * (1 + 3*0.044715*z*z))
    grads = [back(dz.T, x.T), dz.sum(0), back(prob.T, h.T), prob.sum(0)]
    return logits, loss, [g / len(y) for g in grads]


def check(x, y, params, fwd, back):
    ref, loss, grads = batch(x, y, params, cpu, cpu)
    got, actual, result = batch(x, y, params, fwd, back)
    np.testing.assert_allclose(actual, loss, rtol=0.005)
    for name, a, b in zip(('logits', 'dw', 'db', 'dv', 'dc'), [got]+result, [ref]+grads):
        error = np.linalg.norm(a-b) / np.linalg.norm(b)
        print(f'{name} relative_L2={error:.6g}')
        if not error < 0.01:
            raise ValueError(f'{name} failed')


def run(args, mm=cpu, count=lambda: 0):
    rng = np.random.default_rng(args.seed)
    params = []
    for fan_in, fan_out in [(784, 256), (256, 10)]:
        params.extend([rng.normal(0, (2/fan_in)**0.5, (fan_out, fan_in)).astype(np.float32),
                       np.zeros(fan_out, np.float32)])
    back = mm if args.mode == 'hybrid' else cpu
    print(f'mode={args.mode} seed={args.seed} numpy={np.__version__}', flush=True)
    start_count = count()
    check(train_x[:BATCH], train_y[:BATCH], params, mm, back)
    print(f'check submissions={count()-start_count}', flush=True)
    if args.check_only:
        return
    moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0
    total = eval_total = 0.
    submissions = eval_submissions = 0
    for epoch in range(1, args.epochs+1):
        before = count()
        start = perf_counter()
        batches = rng.permutation(len(train_y))[:len(train_y)//BATCH*BATCH].reshape(-1, BATCH)
        losses = []
        for ids in batches:
            _, loss, grads = batch(train_x[ids], train_y[ids], params, mm, back)
            if not np.isfinite(loss):
                raise FloatingPointError(f'loss at step {step}')
            losses.append(loss)
            step += 1
            for p, g, (m, v) in zip(params, grads, moments):
                m *= 0.9
                m += 0.1*g
                v *= 0.999
                v += 0.001*g*g
                p -= (0.001/(1-0.9**step))*m / (np.sqrt(v/(1-0.999**step))+1e-8)
        elapsed = perf_counter()-start
        total += elapsed
        after = count()
        submissions += after-before
        start = perf_counter()
        predictions = np.concatenate([forward(test_x[i:i+BATCH], params, mm)[0].argmax(1)
                                      for i in range(0, len(test_y), BATCH)])
        accuracy = (predictions == test_y).mean()
        evaluation = perf_counter()-start
        eval_total += evaluation
        eval_submissions += count()-after
        print(f'epoch={epoch} step={step} loss={np.mean(losses):.6f} test={accuracy:.2%} '
              f'train_s={elapsed:.3f} submissions={after-before} eval_s={evaluation:.3f}', flush=True)
    print(f'steps={step} train_s={total:.3f} ms/step={total*1000/step:.3f} '
          f'images/s={step*BATCH/total:.1f} submissions={submissions} '
          f'eval_s={eval_total:.3f} eval_submissions={eval_submissions}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['cpu', 'forward', 'hybrid'])
    parser.add_argument('--lib', type=Path, default=Path('~/freeane/.ci/shared/libfreeane.so'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, choices=range(1, 6), default=5)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    train_x, train_y, test_x, test_y = map(load, HASHES)
    if args.mode == 'cpu':
        run(args)
    else:
        with device(args.lib) as backend:
            run(args, *backend)
