#!/usr/bin/env python3
"""Isolate the complete encoder's first fused GELU from its convolution on M1."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gpt2.hwx import parse_tasks
from qwen35.weights import SafeTensors
from whisper.encoder_kernel import reconstruct, require
from whisper.replay_encoder import Encoder
from whisper.scripts.benchmark_asahi import compare, digest


def convolution_prefix(commands, coefficients, disable_gelu):
    """Keep the original coefficient BAR boundary; terminate after task six."""
    tasks = parse_tasks(commands, 504, 1783)
    task = tasks[6]
    regs = task["registers"]
    require((regs[12], regs[16], regs[20]) == (80, 384, (1 << 16) | 3000),
            "unexpected first convolution dimensions")
    data = bytearray(commands)
    header = task["header"].copy()
    header[0] |= 1 << 25
    header[1] &= 65535
    header[7] = 0
    struct.pack_into("<10I", data, task["offset"], *header)
    if disable_gelu:
        # A fused LUT precedes each engine's bias/weight packet. Disabling the
        # activation also requires skipping it, otherwise it becomes weights.
        changes = {0xc804: regs[0xc804] & ~(3 << 16)}
        require((regs[0xc804] >> 16) & 3 == 2, "expected fused LUT activation")
        for engine in range(16):
            if not regs[0x1f808 + 4 * engine] & 1:
                continue
            address, length = regs[0x1f848 + 4 * engine], regs[0x1f888 + 4 * engine]
            require(length > 128 and address + length <= len(coefficients), "invalid coefficient bounds")
            require(coefficients[address:address + 128] == coefficients[:128], "unexpected GELU table")
            changes[0x1f848 + 4 * engine] = address + 128
            changes[0x1f888 + 4 * engine] = length - 128
        cursor = task["offset"] + (44 if header[6] & (1 << 24) else 40)
        while cursor < task["offset"] + task["size"]:
            packet, = struct.unpack_from("<I", data, cursor)
            cursor += 4
            if not packet:
                continue
            count, address = (packet >> 26) + 1, packet & 0x3ffffff
            for index in range(count):
                reg = address + 4 * index
                if reg in changes:
                    struct.pack_into("<I", data, cursor + 4 * index, changes.pop(reg))
            cursor += 4 * count
        require(not changes, "missing convolution registers")
    parse_tasks(data, 504, 7)
    return bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "whisper/models/hf-tiny.en/model.safetensors")
    parser.add_argument("--inputs", type=Path, required=True, help="FP16 mel arrays prepared by verify_complete_encoder.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    meta, payloads = reconstruct(args.checkpoint)
    programs = {kind: convolution_prefix(payloads["commands"], payloads["coefficients"], kind == "linear")
                for kind in ("fused", "linear")}
    import torch
    import torch.nn.functional as functional
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    weights = SafeTensors(args.checkpoint)
    weight = torch.from_numpy(weights.tensor("model.encoder.conv1.weight").astype(np.float32))
    bias = torch.from_numpy(weights.tensor("model.encoder.conv1.bias").astype(np.float32))
    report = dict(status="RUNNING", utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  scope="Seven-task first-convolution probe; no decoder or model acceptance claim",
                  checkpoint_sha256=meta["checkpoint"]["sha256"], linear_relative_l2_gate=.005,
                  payload_sha256={k:hashlib.sha256(v).hexdigest() for k, v in payloads.items()},
                  program_sha256={k:hashlib.sha256(v).hexdigest() for k, v in programs.items()}, records=[])
    encoder = None
    try:
        encoder = Encoder(args.checkpoint)
        encoder.request.td_count = 7
        for name in ("jfk", "jfk-first-5s", "jfk-repeat"):
            path = args.inputs / (name + "-mel.npy")
            mel = np.load(path, allow_pickle=False)
            require(mel.shape == (80, 3000) and mel.dtype == np.dtype("<f2") and np.isfinite(mel).all(),
                    "expected finite FP16 mel [80,3000]")
            with torch.no_grad():
                reference = functional.conv1d(torch.from_numpy(mel.astype(np.float32)[None]),
                                              weight, bias, padding=1).transpose(1, 2)[0].contiguous()
                expected_gelu = functional.gelu(reference).numpy()
            outputs = {}
            encoder.buffers[5].write(mel.tobytes())
            for kind, commands in programs.items():
                encoder.buffers[0].write(commands)
                encoder.buffers[3].write(bytes(encoder.buffers[3].size))
                encoder.ioctl(encoder.fd, encoder.submit_opcode, encoder.request)
                value = np.frombuffer(encoder.buffers[3].map[:3000 * 384 * 2], "<f2").reshape(3000, 384).copy()
                require(np.isfinite(value).all(), "nonfinite convolution output")
                outputs[kind] = value
                np.save(args.output / (name + "-" + kind + ".npy"), value)
            with torch.no_grad():
                same_input_gelu = functional.gelu(torch.from_numpy(outputs["linear"].astype(np.float32))).numpy()
            record = dict(audio=name, mel_file_sha256=digest(path),
                          linear_vs_fp32=compare(reference.numpy(), outputs["linear"]),
                          fused_gelu_vs_fp32=compare(expected_gelu, outputs["fused"]),
                          lut_vs_exact_same_input=compare(same_input_gelu, outputs["fused"]))
            report["records"].append(record)
            require(record["linear_vs_fp32"]["nrmse"] < .005, "linear convolution gate failed")
            print(json.dumps(record), flush=True)
        report["status"] = "DIAGNOSED"
    except BaseException as error:
        report.update(status="FAIL", error=str(error))
        raise
    finally:
        if encoder:
            encoder.close()
        report["source_sha256"] = digest(Path(__file__).resolve())
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
