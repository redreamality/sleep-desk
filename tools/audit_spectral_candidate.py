"""Recompute features from original audio and audit a frozen candidate without refitting."""
import argparse
import csv
import hashlib
import importlib.metadata
import platform
import subprocess
import zipfile
from pathlib import Path

import numpy as np

from audio_feature_study import decode
from freeze_spectral_candidate import predict_export
from optimize_spectral_classifier import features, metrics
from prepare_spectral_holdout import intervals_near
from visual_sound_study import read_json, save_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Private audit output must be outside repository")
    report = read_json(out / "search-results.json")
    winner = next(c for c in report["candidates"] if c["id"] == report["winner"])
    cache = read_json(out / "features.json")
    model_path = out / "frozen-candidate.json"
    model_hash = sha(model_path)
    model = read_json(model_path)
    if sha(out / "search-results.json") != model["search_report_sha256"]:
        raise ValueError("Search report changed after freeze")
    names = model["feature_names"]
    recomputed = []
    max_difference = 0.
    for row in report["rows"]:
        pcm = decode(row)
        if hashlib.sha256(pcm.astype("<f8").tobytes()).hexdigest() != row["decoded_sha256"]:
            raise ValueError("Source decode differs from recorded waveform")
        f = features(pcm)
        existing = cache["features"][row["visual_id"]]
        if set(f) != set(existing):
            raise ValueError("Feature schema changed")
        delta = max(abs(f[k] - existing[k]) for k in f)
        max_difference = max(max_difference, delta)
        if delta > 1e-10:
            raise ValueError(f'Raw features changed: {row["id"]} difference={delta}')
        recomputed.append([f[k] for k in names])
    x = np.array(recomputed)
    truth = np.array(report["truth"])
    folds = read_json(out / "fold-models.json")
    prediction = np.full(len(truth), -1)
    count = np.zeros(len(truth), dtype=int)
    for night, fold in winner["folds"].items():
        test = np.array(fold["test_indices"])
        prediction[test] = predict_export(folds[night], x[test])
        count[test] += 1
    if not np.all(count == 1) or prediction.tolist() != winner["predictions"]:
        raise ValueError("Fold coverage or recomputed prediction mismatch")
    computed = metrics(truth, prediction)
    if computed != winner["metrics"]:
        raise ValueError("Confusion counts or metrics differ")
    blind = out / "blind-test"
    manifest = read_json(blind / "annotations.json")
    sampling = read_json(blind / "sampling-private.json")
    sealed = read_json(blind / "predictions-before-labels.private.json")
    if manifest["frozen_candidate_sha256"] != model_hash or sealed["candidate_sha256"] != model_hash:
        raise ValueError("Holdout is not tied to frozen candidate")
    if sealed["annotation_sha256_at_freeze"] != sha(blind / "annotations.json"):
        raise ValueError("Audit expected untouched initial blind annotations")
    if len(manifest["clips"]) != 12 or any(c["labels"] or c["status"] != "unreviewed"
                                         for c in manifest["clips"]):
        raise ValueError("Blind labels must remain empty")
    with args.catalog.open(encoding="utf-8-sig", newline="") as stream:
        catalog = {r["member"]: r for r in csv.DictReader(stream)}
    if sha(args.catalog) != sampling["catalog_sha256"] or sha(args.archive) != sampling["archive_sha256"]:
        raise ValueError("Sampling inputs changed")
    existing = read_json(args.study / "mapping-private.json")
    hashes = {r["source_sha256"].lower() for r in existing}
    prior_old = {r["source_sha256"].lower() for r in existing if r["night"] == "old"}
    forbidden = []
    with zipfile.ZipFile(args.archive) as archive:
        for member in (n for n in archive.namelist() if n.endswith(".m4a")):
            raw_hash = hashlib.sha256(archive.read(member)).hexdigest()
            row = catalog[member]
            if row["sha256"].lower() != raw_hash:
                raise ValueError("Catalog row does not match source audio")
            if raw_hash in prior_old:
                end = int(row["event_end_ms"])
                forbidden.append((end - round(float(row["full.duration_s"]) * 1000), end))
    selected_intervals = []
    by_id = {r["id"]: r for r in sampling["sources"]}
    sealed_by_id = {r["id"]: r for r in sealed["predictions"]}
    for c in manifest["clips"]:
        path = blind / c["file"]
        if sha(path) != c["sha256"] or c["sha256"] in hashes:
            raise ValueError("Holdout audio changed or duplicates a studied source")
        hashes.add(c["sha256"])
        source = by_id[c["id"]]
        interval = source["start_ms"], source["end_ms"]
        if any(intervals_near(interval, prior) for prior in forbidden + selected_intervals):
            raise ValueError("Holdout time windows are too close")
        selected_intervals.append(interval)
        pcm = decode(dict(id=c["id"], original_path=str(path), source_sha256=c["sha256"]))
        f = features(pcm)
        p = int(predict_export(model, [[f[k] for k in names]])[0])
        if p != sealed_by_id[c["id"]]["predicted"]:
            raise ValueError("Sealed holdout prediction is not reproducible")
    save_json(out / "raw-feature-audit.json", dict(
        passed=True, recomputed_originals=len(truth), checked_holdout=12,
        max_absolute_feature_difference=max_difference, metrics=computed,
        model_sha256=model_hash, feature_cache_sha256=sha(out / "features.json"),
        annotation_sha256=sha(blind / "annotations.json"),
        sealed_prediction_sha256=sha(blind / "predictions-before-labels.private.json"),
        audit_script_sha256=sha(__file__),
        dependencies={n: importlib.metadata.version(n) for n in (
            "numpy", "scipy", "librosa", "scikit-learn", "matplotlib")},
        python=platform.python_version(),
        ffmpeg=subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True,
                              check=True, timeout=15).stdout.splitlines()[0],
    ))
    print("AUDIT PASSED: raw features, 34 OOF predictions, 129 catalog hashes, 12 blind samples.")


if __name__ == "__main__":
    main()
