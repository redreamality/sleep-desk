"""Prepare new blind labels only after freezing an offline candidate."""
import argparse
import csv
import hashlib
import random
import zipfile
from pathlib import Path

import numpy as np

from audio_feature_study import decode
from freeze_spectral_candidate import predict_export, selected_features
from visual_sound_study import read_json, save_json, sha

GAP_MS = 30000


def intervals_near(a, b, gap=GAP_MS):
    return a[0] <= b[1] + gap and b[0] <= a[1] + gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Keep private test audio outside repository")
    if out.exists():
        raise ValueError("Refusing to overwrite holdout files or human labels")
    model_hash = sha(args.candidate)
    model = read_json(args.candidate)
    validation = read_json(args.candidate.with_name("frozen-validation.json"))
    if validation["model_sha256"] != model_hash or validation["metrics"]["f1"] < .8:
        raise ValueError("Candidate is not verified/frozen")
    if model["feature_extractor_sha256"] != sha(Path(__file__).with_name("audio_feature_study.py")):
        raise ValueError("Feature implementation changed after freeze")
    seen = read_json(args.study / "mapping-private.json")
    source_hashes = {r["source_sha256"].lower() for r in seen}
    old_hashes = {r["source_sha256"].lower() for r in seen if r["night"] == "old"}
    with args.catalog.open(encoding="utf-8-sig", newline="") as stream:
        catalog = {r["member"]: r for r in csv.DictReader(stream)}
    entries = []
    with zipfile.ZipFile(args.archive) as archive:
        for member in sorted(n for n in archive.namelist() if n.endswith(".m4a")):
            raw = archive.read(member)
            source_hash = hashlib.sha256(raw).hexdigest()
            record = catalog.get(member)
            if record is None:
                raise ValueError("Missing source window metadata")
            duration = float(record["full.duration_s"])
            end = int(record["event_end_ms"])
            start = end - round(duration * 1000)
            if not np.isfinite(duration) or duration <= 0 or start >= end:
                raise ValueError("Invalid source interval")
            entries.append(dict(member=member, source_sha256=source_hash,
                                start_ms=start, end_ms=end, duration_s=duration))
        if len({r["source_sha256"] for r in entries}) != len(entries):
            raise ValueError("Duplicate source recordings in pool")
        forbidden = [(r["start_ms"], r["end_ms"]) for r in entries if r["source_sha256"] in old_hashes]
        if len(forbidden) != len(old_hashes):
            raise ValueError("Not every previously studied old recording was found")
        unseen = [r for r in entries if r["source_sha256"] not in source_hashes]
        eligible = [r for r in unseen if not any(
            intervals_near((r["start_ms"], r["end_ms"]), interval) for interval in forbidden)]
        rng = random.Random(20261005)
        rng.shuffle(eligible)
        selected = []
        for row in eligible:
            if any(intervals_near((row["start_ms"], row["end_ms"]),
                                  (other["start_ms"], other["end_ms"])) for other in selected):
                continue
            selected.append(row)
            if len(selected) == 12:
                break
        if len(selected) != 12:
            raise ValueError("Insufficient disjoint unseen clips; do not weaken selection gate")
        rng.shuffle(selected)
        out.mkdir(parents=True)
        annotations, predictions, sources = [], [], []
        for index, row in enumerate(selected, 1):
            name = f"N{index:03}"
            path = out / f"{name}.m4a"
            raw = archive.read(row["member"])
            path.write_bytes(raw)
            if sha(path) != row["source_sha256"]:
                raise ValueError("Extracted audio hash mismatch")
            pcm = decode(dict(id=name, original_path=str(path),
                              source_sha256=row["source_sha256"]))
            if abs(len(pcm) / 16000 - row["duration_s"]) > .05:
                raise ValueError("Window catalog duration differs from new decoding")
            vector = selected_features(pcm, model["feature_names"])
            predicted = int(predict_export(model, vector.reshape(1, -1))[0])
            predictions.append(dict(id=name, predicted=predicted,
                                    margin=float(vector @ np.array(model["weights"]) + model["bias"])))
            annotations.append(dict(id=name, file=path.name, batch=(index - 1) // 6 + 1,
                                    sha256=row["source_sha256"], labels=[], certainty=None,
                                    note="", status="unreviewed"))
            sources.append(dict(id=name, **row,
                                interval_precision="estimated full AAC window from logged end minus decoded duration"))
        manifest = dict(
            version=1, role="prospective same-night unseen-clip validation; not a new-night benchmark",
            frozen_candidate_sha256=model_hash,
            label_options=["snore", "breathing", "cough", "speech", "rustle_contact",
                           "background", "other", "no_audible_event", "unclear"],
            clips=annotations,
        )
        save_json(out / "annotations.json", manifest)
        save_json(out / "predictions-before-labels.private.json", dict(
            candidate_sha256=model_hash, annotation_sha256_at_freeze=sha(out / "annotations.json"),
            predictions=predictions))
        save_json(out / "sampling-private.json", dict(
            archive_sha256=sha(args.archive), catalog_sha256=sha(args.catalog),
            script_sha256=sha(__file__), seed=20261005, gap_ms=GAP_MS,
            archive_clip_count=len(entries), unseen_count=len(unseen),
            time_separated_pool_count=len(eligible), count=len(selected), sources=sources,
            limitations=["Estimated windows, not sample-accurate source alignment.",
                         "Same old night as some development clips; not independent-night generalization.",
                         "Source ZIP representative-clip selection remains a sampling bias.",
                         "No predictions or old automatic classes used for sample selection."]))
    if sha(args.candidate) != model_hash:
        raise ValueError("Frozen candidate changed during test preparation")
    print(f"Prepared {len(selected)} new blind clips from {len(unseen)} unseen sources.")
    print("Predictions frozen separately before any new human labels.")


if __name__ == "__main__":
    main()
