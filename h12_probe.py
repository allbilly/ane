"""Bounded, offline differential compilation of synthetic Espresso projections."""
import plistlib
import subprocess
import sys
import tempfile
from pathlib import Path

from h12 import decode, text


def registers(data):
    for task in decode(text(data)):
        yield {addr + 4*i: v for addr, words in task["writes"] for i, v in enumerate(words)}


def probe(root):
    root = root.resolve()
    out = Path(tempfile.mkdtemp(prefix="strides-", dir=root))
    print(out)
    for m in (32, 128):
        src = root / f"dynamic-{m}-576-576-ir"
        variants = [(None, 0), ("lhs", 64), ("rhs", 64), ("product@output", 64),
                            ("lhs", 256), ("rhs", 256), ("product@output", 256),
                            ("lhs", 0), ("product@output", 0), ("rhs", 0)]
        if m == 32:
            variants.extend(("rows", r) for r in (8,16,24,40,48,56,64,72,96,160,192,256))
        for port, extra in variants:
            graph = plistlib.loads((src / "net.plist").read_bytes())
            net = graph["net"]
            net["Weights"] = [str(src / w) for w in net["Weights"]]
            if port == "rows":
                net["lhs"].update(InputHeight=extra, InputPlaneStride=1152*extra)
                net["product@output"]["OutputPlaneStride"] = 1152*extra
                net["productmatmult"]["OutputChannels"] = extra
            elif port:
                prefix = "Output" if port == "product@output" else "Input"
                net[port][prefix+"RowStride"] += extra
                net[port][prefix+"PlaneStride"] += extra*(576 if port == "rhs" else m) or 4096
            folder = out / f"{m}-{port}-{extra}"
            folder.mkdir()
            model = folder / "net.plist"
            model.write_bytes(plistlib.dumps(graph))
            with (folder / "compiler.log").open("w") as log:
                subprocess.run([root / "compile", model, "h12", folder], check=True,
                               timeout=60, stdout=log, stderr=subprocess.STDOUT)
            data = (folder / "model.hwx").read_bytes()
            if port == "rows":
                tasks = decode(text(data))
                tiles = [(t["header"], dict(t["writes"])) for t in tasks
                         if dict(t["writes"])[0x18800][0] == 0xc001]
                if not tiles:
                    if extra != 8:
                        raise ValueError("unexpected kernel source")
                    print(extra, "alternate eight-row schedule")
                    continue
                for j, (header, r) in enumerate(tiles):
                    lanes = sum((r[0x18800+i*128][0] & 1) << i for i in range(8))
                    assert lanes == (header[6] >> 16) & 255
                    assert (r[0][8] >> 19) & 3 == lanes.bit_count().bit_length()-1
                    assert bool(r[0xc800][0] & 0x1000000) == (j == 0)
                    assert bool(r[0xc800][0] & 0x200000) == (j+1 < len(tiles))
                    assert r[0x4800][4] == 576*r[0x4800][3]
                print(extra, "rows:", [r[0][3] for _, r in tiles], "OK")
                continue
            current = list(registers(data))
            if not port:
                original = (root / f"dynamic-{m}-576-576-h12/model.hwx").read_bytes()
                if text(original) != text(data):
                    raise ValueError("control compilation differs")
                base = current
                continue
            if len(current) != len(base):
                raise ValueError("schedule changed")
            changes = {(i, a): y[a]-x[a] for i, (x, y) in enumerate(zip(base, current))
                       for a in x if x[a] != y[a]}
            expected = {}
            if port != "rhs":
                first = 0xc808 if port == "lhs" else 0x10808
                task = (3 if m == 32 else 4) if port == "lhs" else len(base)-1
                plane = first+4 if port != "lhs" and m == 128 else first
                expected[task, plane] = extra*m or 4096
                if extra:
                    expected[task, first+4 if plane == first else first] = extra
            if changes != expected:
                raise ValueError((m, port, extra, changes, expected))
            print(m, port, extra or "plane-only", {hex(a): d for (_, a), d in changes.items()})


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
