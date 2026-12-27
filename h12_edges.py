"""Compile equal-size tapped graphs with a single changed data dependency."""
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile

from h12 import decode, mappings, memory_info, text


def compile_edges(root, out, parents, width, channels=192, hidden=0):
    src = root / "conv-128-576-576-ir"
    graph = plistlib.loads((src / "net.plist").read_bytes())
    net = graph["net"]
    net["Weights"] = [str(src / w) for w in net["Weights"]]
    lhs = net.pop("lhs")
    op = net.pop("product")
    output = net.pop("product@output")
    net.update(Inputs=[], Units=[], Outputs=[])
    for i, parent in enumerate(parents):
        name = f"y{i}"
        source = f"x{i}" if parent == "-" else f"y{parent}"
        if parent == "-":
            net["Inputs"].append(source)
            net[source] = dict(lhs, InputChannels=channels, InputWidth=width,
                               InputRowStride=2*width, InputPlaneStride=2*width)
        net["Units"].append(name)
        net[name] = dict(op, Name=name, UnescapedName=name, Bottom=source,
                         UnescapedBottom=source, OutputChannels=channels, EspressoLayerName=name)
        net["Outputs"].append(name+"@output")
        net[name+"@output"] = dict(output, Bottom=name, OutputRowStride=2*width,
                                   OutputPlaneStride=2*width)
    for i in range(len(parents)-1):
        if hidden & (1 << i):
            label = f"y{i}@output"
            net["Outputs"].remove(label)
            del net[label]
    folder = out / f"w{width}-c{channels}-{parents}-h{hidden}"
    folder.mkdir()
    model = folder / "net.plist"
    model.write_bytes(plistlib.dumps(graph))
    with (folder / "compiler.log").open("w") as log:
        subprocess.run([root / "compile", model, "h12", folder], stdout=log,
                       stderr=subprocess.STDOUT, timeout=60, check=True)
    return (folder / "model.hwx").read_bytes()


def show(blob):
    names = mappings(blob)
    for task in decode(text(blob)):
        flow = memory_info(task, names)
        h = task["header"]
        local = dict(task["writes"])[0x4800]
        print(f"{flow['read']['region']}→{flow['write']['region']}:"
              f"{h[4]&65535:04x}/{h[6]&65535:04x}/{local[1]:x}/{local[5]:x}", end=" ")
    print()


def check(blob, parents, hidden):
    names = mappings(blob)
    tasks = decode(text(blob))
    if len(tasks) != len(parents):
        raise ValueError("expected one task per convolution")
    for i, task in enumerate(tasks):
        flow = memory_info(task, names)
        if hidden:
            # Only sequential graphs are tested with hidden intermediates.
            src = "local" if i and hidden & (1 << (i-1)) else f"y{i-1}" if i else "x0"
            dst = "local" if hidden & (1 << i) else f"y{i}"
        else:
            dst = flow["write"]["region"]
            j = int(dst[1:])
            src = f"x{j}" if parents[j] == "-" else f"y{parents[j]}"
        assert flow["read"]["region"] == src and flow["write"]["region"] == dst
        assert flow["pair_producer"] == (i % 2 == 0 and dst == "local")
        assert flow["pair_consumer"] == (i % 2 == 1 and src == "local")
        phase = 0x9800 if i == 0 or (i == len(tasks)-1 and i%2) else 0x800 if i%2 else 0x9000
        assert flow["phase_bits"] == phase
    return [t["header"][4] & 0xffff for t in tasks]


def run(root):
    out = Path(tempfile.mkdtemp(prefix="edges-", dir=root))
    print(out, flush=True)
    for parents in ("---", "--0", "--1", "-00", "-01", "-0-", "-0", "--"):
        blob = compile_edges(root, out, parents, 128)
        check(blob, parents, 0)
        show(blob)
    for channels in (192, 384):
        for mask in range(32):
            blob = compile_edges(root, out, "-01234", 256, channels, mask)
            bits = check(blob, "-01234", mask)
            if mask in (0, 1, 2, 4, 8, 16, 31):
                print(channels, f"{mask:05b}", *(f"{x:04x}" for x in bits))
    print("8 edge controls and 64 six-task tap combinations passed")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
