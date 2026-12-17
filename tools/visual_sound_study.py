"""Local, model-free spectrogram inspection; audio/labels stay outside tracked output."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from audio_feature_study import decode

SR = 16000


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spectra(y, nfft=1024):
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
    hz, times, z = signal.stft(y, fs=SR, nperseg=nfft, noverlap=nfft - 160,
                              boundary=None, padded=False, scaling="spectrum")
    db = 20 * np.log10(np.maximum(abs(z), 1e-8))
    return hz, times, db


def prepare(args):
    out = args.output.resolve()
    repo = Path(__file__).resolve().parents[1]
    if out.is_relative_to(repo):
        raise ValueError("Keep private figures and manifests outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "mapping-private.json").exists():
        raise ValueError("Refusing to replace a frozen visual study")
    old = read_json(args.old)["records"]
    current = read_json(args.new / "annotations.json")
    records = [dict(id=r["id"], night="old", original_path=r["original_path"],
                    source_sha256=r["source_sha256"], human_label=r["sound_label"],
                    uncertain=r["context_required"]) for r in old]
    records += [dict(id=r["id"], night="new", original_path=str(args.new / r["file"]),
                     source_sha256=r["sha256"].lower(),
                     human_label=r["labels"][0] if r["labels"] else None,
                     uncertain=r["labels"] == ["unclear"]) for r in current["clips"]]
    assert len({r["source_sha256"].lower() for r in records}) == len(records)
    random.Random(20261005).shuffle(records)
    for i, r in enumerate(records, 1):
        r["visual_id"] = f"V{i:03}"
    waves = {r["visual_id"]: decode(r) for r in records}
    np.savez_compressed(out / "decoded-audio-private.npz", **waves)
    save_json(out / "mapping-private.json", records)
    save_json(out / "protocol.json", dict(
        scope="Exploratory visual inspection, not a blind independent evaluation.",
        warnings=[
            "Some original figures and human labels were already visible in prior conversation.",
            "Do not read mapping-private.json until visual decisions are frozen.",
            "Per-frequency contrast amplifies weak noise; always compare the absolute panel.",
            "Unreviewed audio has no ground truth; predictions are not automatic annotations.",
            "All data are selected exports from two nights, not random independent recordings.",
        ],
        seed=20261005, script_sha256=sha(__file__), total=len(records),
        old_annotation_sha256=sha(args.old), new_annotation_sha256=sha(args.new / "annotations.json"),
    ))
    for page, offset in enumerate(range(0, len(records), 6), 1):
        subset = records[offset:offset + 6]
        fig, axes = plt.subplots(len(subset), 2, figsize=(14, 3 * len(subset)),
                                 squeeze=False, constrained_layout=True)
        for row, r in enumerate(subset):
            name = r["visual_id"]
            y = waves[name]
            hz, times, db = spectra(y)
            baseline = np.quantile(db, .2, axis=1, keepdims=True)
            rms = 20 * np.log10(max(float(np.sqrt(np.mean(y * y))), 1e-12))
            axes[row, 0].pcolormesh(times, hz / 1000, db, cmap="magma",
                                   vmin=-100, vmax=-30, shading="auto")
            axes[row, 0].set(title=f"{name} | absolute -100..-30 dB | RMS {rms:.1f} dBFS",
                             ylim=(0, 4), ylabel="kHz", xlabel="Seconds")
            axes[row, 1].pcolormesh(times, hz / 1000, db - baseline, cmap="viridis",
                                   vmin=0, vmax=20, shading="auto")
            axes[row, 1].set(title=f"{name} | low-band contrast 0..20 dB (not loudness)",
                             ylim=(0, 1.5), ylabel="kHz", xlabel="Seconds")
        fig.savefig(out / f"sheet-{page:02}.png", dpi=125)
        plt.close(fig)
    print(f"Prepared {len(records)} shuffled audio spectra in {page} sheets. Mapping withheld.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())
