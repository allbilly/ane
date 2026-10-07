#!/usr/bin/env python3
"""Check full ANE replay against HF on the exact FP16 native frontend inputs."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper.encoder_kernel import reconstruct
from whisper.replay_encoder import Encoder
from whisper.scripts.benchmark_asahi import compare, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--captures", type=Path, required=True, help="Three native CPU captures from benchmark_asahi.py")
    p.add_argument("--hf-model", type=Path, default=ROOT / "whisper/models/hf-tiny.en")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true", help="Prepare references without opening the ANE device")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="RUNNING", utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  kernel=platform.release(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                  scope="Complete encoder against independent HF on rounded FP16 native mel; captured macOS output comparison requires external fixture arrays",
                  hf_encoder_cosine_gate=.999, records=[], captured_macos_comparison="not performed")
    encoder = None
    try:
        meta, payloads = reconstruct(args.hf_model / "model.safetensors")
        report.update(checkpoint_sha256=digest(args.hf_model / "model.safetensors"), tasks=meta["td_count"],
                      payload_sha256={k:hashlib.sha256(v).hexdigest() for k, v in payloads.items()})
        import torch
        from transformers import WhisperForConditionalGeneration
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        hf = WhisperForConditionalGeneration.from_pretrained(args.hf_model, local_files_only=True).eval()
        for name in ("jfk", "jfk-first-5s", "jfk-repeat"):
            path = args.captures / (name + "-cpu") / "mel.f32"
            mel = np.fromfile(path, "<f4").reshape(80, 3000).astype("<f2")
            if not np.isfinite(mel).all():
                raise ValueError("nonfinite FP16 frontend input")
            with torch.no_grad():
                reference = hf.model.encoder(torch.from_numpy(mel.astype(np.float32)[None])).last_hidden_state.numpy()[0]
            np.save(args.output / (name + "-mel.npy"), mel)
            np.save(args.output / (name + "-hf.npy"), reference)
            record = dict(audio=name,source_mel_sha256=digest(path),
                          fp16_mel_sha256=hashlib.sha256(mel.tobytes()).hexdigest(),
                          hf_reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest())
            report["records"].append(record)
        del hf
        if not args.prepare_only:
            encoder = Encoder(args.hf_model / "model.safetensors")
            for record in report["records"]:
                name = record["audio"]
                mel = np.load(args.output / (name + "-mel.npy"))
                reference = np.load(args.output / (name + "-hf.npy"))
                before, start = encoder.submissions, time.perf_counter()
                actual = encoder(mel)
                elapsed = time.perf_counter()-start
                np.save(args.output / (name + "-ane.npy"), actual)
                error = compare(reference, actual)
                record.update(encoder_vs_hf=error,wall_ms=elapsed*1000,
                              submissions=encoder.submissions-before,
                              output_sha256=hashlib.sha256(actual.tobytes()).hexdigest())
                print(name, json.dumps(error), flush=True)
                if error["cosine"] < .999 or record["submissions"] != 1:
                    raise ValueError("complete encoder HF cosine/submission gate failed: " + name)
            report.update(submissions=encoder.submissions,dispatch_ms=encoder.dispatch_seconds*1000)
        report["status"] = "PREPARED" if args.prepare_only else "PASS"
    except BaseException as error:
        report.update(status="FAIL",error=str(error))
        raise
    finally:
        if encoder:
            encoder.close()
        report["source_sha256"] = {str(p.relative_to(ROOT)):digest(p) for p in
            (Path(__file__).resolve(), ROOT/"whisper/replay_encoder.py", ROOT/"whisper/encoder_kernel.py")}
        (args.output / "summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["status"], args.output / "summary.json", flush=True)


if __name__ == "__main__":
    main()
