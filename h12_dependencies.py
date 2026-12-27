"""Offline dependency and working-set sweep for H12 Espresso convolutions."""
from copy import deepcopy
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile

from h12 import decode, mappings, memory_info, text


def build(root, out, width, topology, rename=False, channels=576):
    src = root / "conv-128-576-576-ir"
    graph = plistlib.loads((src / "net.plist").read_bytes())
    net = graph["net"]
    net["Weights"] = [str(src / w) for w in net["Weights"]]
    net["lhs"].update(InputChannels=channels, InputWidth=width, InputRowStride=2*width, InputPlaneStride=2*width)
    net["product"]["OutputChannels"] = channels
    net["product@output"].update(OutputRowStride=2*width, OutputPlaneStride=2*width)
    if topology != "single":
        if topology == "parallel":
            other = "aaa" if rename else "other"
            net["Inputs"].append(other)
            net[other] = deepcopy(net["lhs"])
        source = other if topology == "parallel" else "product"
        net["second"] = dict(net["product"], Name="second", UnescapedName="second",
                             Bottom=source, UnescapedBottom=source, EspressoLayerName="second")
        net["second@output"] = dict(net["product@output"], Bottom="second")
        net["Units"].append("second")
        net["Outputs"].append("second@output")
        if topology == "chain":
            net["Outputs"].remove("product@output")
            del net["product@output"]
    dest = out / (f"{width}-{topology}" + ("-rename" if rename else "") +
                  (f"-c{channels}" if channels != 576 else ""))
    dest.mkdir()
    source_file = dest / "net.plist"
    source_file.write_bytes(plistlib.dumps(graph))
    with (dest / "compiler.log").open("w") as log:
        subprocess.run([root / "compile", source_file, "h12", dest], check=True,
                       timeout=60, stdout=log, stderr=subprocess.STDOUT)
    blob = (dest / "model.hwx").read_bytes()
    code = text(blob)
    if width == 128 and topology == "single":
        assert code == text((root / "conv-128-576-576-h12/model.hwx").read_bytes())
    return verify(blob, width, topology, rename, channels)


def verify(blob, width, topology, rename=False, channels=576):
    names = mappings(blob)
    tasks = decode(text(blob))
    edges = []
    for i, task in enumerate(tasks):
        flow = memory_info(task, names)
        assert bool(task["header"][6] & 0x8000) == (i+1 < len(tasks))
        for key in ("read", "write"):
            port = flow[key]
            assert bool(port["control"] & 2) == port["external"]
        edges.append((flow["read"]["region"], flow["write"]["region"]))
    if topology == "chain":
        size = channels*2*(width+128)
        spill = size > 2**21
        assert any("scratch" in edge for edge in edges) == spill, (size, edges)
        if spill:
            assert set(edges) == {("lhs", "scratch"), ("scratch", "second")}
        else:
            assert edges[0] == ("lhs", "local") and edges[-1] == ("local", "second")
    elif topology == "tap":
        assert ("product", "second") in edges
    elif topology == "parallel" and width >= 1024:
        assert set(edges) == {("lhs", "product"), ("aaa" if rename else "other", "second")}
    return tasks


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    out = Path(tempfile.mkdtemp(prefix="dependencies-", dir=root))
    print(out, flush=True)
    cases = [(w, t, False, 576) for w in (128, 256, 512, 1024, 2048)
             for t in ("single", "parallel", "tap", "chain")]
    cases.extend((w, "parallel", True, 576) for w in (128, 1024))
    cases.extend((w, "chain", False, 576) for w in (832, 864, 1664, 1728))
    cases.extend((w, "chain", False, c) for c, w in
                 ((384, 2592), (384, 2624), (512, 1920), (512, 1952)))
    for case in cases:
        tasks = build(root, out, *case)
        print(case, len(tasks), " ".join(f"{t['header'][4] >> 28:x}" for t in tasks))
    print(len(cases), "dependency and pressure checks passed")
