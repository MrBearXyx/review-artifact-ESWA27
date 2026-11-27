#!/usr/bin/env python3
"""Export EMA-only inference weights from a trusted BADR training checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted training model_best.pth")
    parser.add_argument("--output", type=Path, required=True, help="New inference .pth file")
    parser.add_argument("--expected-sha256", help="Verify the source checksum before deserialization")
    args = parser.parse_args()
    import torch

    source, output = args.checkpoint.resolve(strict=True), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    source_sha = file_sha256(source)
    if args.expected_sha256 and source_sha != args.expected_sha256.lower():
        raise ValueError("Source checkpoint SHA-256 mismatch")
    # Full training files can include optimizer, scheduler and numpy RNG state.
    training = torch.load(source, map_location="cpu", weights_only=False)
    ema = training["ema_state"]
    persistent_names = list(training["model"])
    if not ema or not persistent_names or not all(isinstance(v, torch.Tensor) for v in ema.values()):
        raise ValueError("Expected a trained checkpoint containing an EMA tensor dictionary")
    # Some non-persistent buffers are tracked by EMAState but absent from the
    # raw model dictionary. Preserve both namespaces as used by the checkpointer.
    persistent = {name: ema[name] for name in persistent_names}
    del training
    public = {"model": persistent, "ema_state": ema}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        tmp = Path(stage) / output.name
        torch.save(public, tmp)
        loaded = torch.load(tmp, map_location="cpu", weights_only=True)
        if loaded.keys() != public.keys():
            raise ValueError("Export has unexpected top-level fields")
        for group in public:
            if public[group].keys() != loaded[group].keys():
                raise ValueError(f"Exported {group} key set mismatch")
            for name, expected in public[group].items():
                actual = loaded[group][name]
                if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                    raise ValueError(f"Exported tensor mismatch: {group}/{name}")
        for name, tensor in loaded["model"].items():
            if tensor.data_ptr() != loaded["ema_state"][name].data_ptr():
                raise ValueError(f"Exported EMA storage is duplicated: {name}")
        tmp.replace(output)
    print(json.dumps({"source_sha256": source_sha, "sha256": file_sha256(output),
                      "bytes": output.stat().st_size, "model_keys": len(persistent),
                      "ema_keys": len(ema)}, indent=2))


if __name__ == "__main__":
    main()
