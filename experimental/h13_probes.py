"""Reproduce H13 secondary-input observations or inspect nonlinear tables.

Run as python3 -m experimental.h13_probes from the repository root.
Only --compiler requires macOS. No device commands are submitted.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from gpt2.hwx import parse_container
from hwx_parsing import H13_KERNELDMA_START, H13_NE_START, h13_tasks


def inspect(path):
    raw = path.read_bytes()
    container = parse_container(raw)
    thread = container["thread"]
    section, = (s for s in container["sections"] if s["name"] == "__text")
    text = raw[section["offset"]:section["offset"] + section["size"]]
    segments = {s["vmaddr"]: s for s in container["segments"] if s["name"].startswith("__KERN_")}
    formulas = {
        struct.pack("<33e", *(2**(i/32) for i in range(33))): "exp2",
        struct.pack("<33e", *(64/(32+i) for i in range(33))): "reciprocal",
    }
    state, counts = {}, Counter()
    dma = H13_KERNELDMA_START // 4
    tasks = 0
    for _, header, writes in h13_tasks(text):
        tasks += 1
        state.update(writes)
        mac = state.get(H13_NE_START//4 + 1, 0)
        if (mac >> 16) & 3 != 2 or not header[9] & 32:
            continue
        # Only interpret KBase0 when it selects the start of a static segment.
        segment = segments.get(thread["bars"][header[9] & 31])
        if segment is None:
            continue
        for lane in range(16):
            if not state.get(dma+2+lane, 0) & 1:
                continue
            base, size = state[dma+18+lane], state[dma+34+lane]
            if (base | size) & 63 or size < 128 or base+size > segment["filesize"]:
                raise ValueError(f"invalid KDMA table range in task {tasks-1}, lane {lane}")
            start = segment["fileoff"] + base + 8
            counts[formulas.get(raw[start:start+66], "unclassified")] += 1
    if tasks != thread["td_count"]:
        raise ValueError("task count mismatch")
    return {"tasks": tasks, "lane_tables": dict(counts)}


def probe(compiler, op, left, right):
    def tensor(shape):
        return "tensor<fp16,[1,%d,%d,%d]>" % shape

    ty = tensor(left)
    mil = f"""program(1.3) {{
func main<ios18>({ty} x, {tensor(right)} y) {{
    {ty} z = {op}(x=x,y=y)[name=string("z")];
}} -> (z);
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"model.mil").write_text(mil)
        subprocess.run([compiler, root, root/"out"], check=True)
        raw = (root/"out/model.hwx").read_bytes()
    section, = (s for s in parse_container(raw)["sections"] if s["name"] == "__text")
    state = {}
    for _, _, writes in h13_tasks(raw[section["offset"]:section["offset"]+section["size"]]):
        state.update(writes)
    return {"op": op, "left": left, "right": right,
            "src_dma": [state[a//4] for a in range(0x13808, 0x13830, 4)],
            "l2": [state[a//4] for a in range(0x4808, 0x4830, 4)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--compiler", type=Path, help="path to gpt2/training/build/dump_hwx")
    group.add_argument("--inspect", type=Path, help="H13 HWX file with static coefficients")
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(inspect(args.inspect)))
        return
    for shape in ((32, 1, 32), (32, 1, 65), (64, 1, 65), (64, 3, 65), (64, 3, 129)):
        print(json.dumps(probe(args.compiler.resolve(), "add", shape, shape)))
    for right in ((1, 1, 65), (64, 1, 1), (1, 1, 1)):
        print(json.dumps(probe(args.compiler.resolve(), "sub", (64, 1, 65), right)))


if __name__ == "__main__":
    main()
