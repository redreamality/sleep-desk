"""Local diagnostic comparison across annotated nights, never a release accuracy claim."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from scipy import signal

from audio_feature_study import decode, extract_features, GROUPS, metrics, model

SR = 16000
WINDOW = 15600
HOP = 7680
SHA = "141fba1cdaae842c816f28edc4937e8b4f0af4c8df21862ccc6b52dc567993c3"
SEMANTIC = ("Snoring", "Breathing", "Speech", "Creak", "Sigh", "Cough", "Silence", "Noise")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class FrozenModel:
    def __init__(self, path, labels):
        assert digest(path) == SHA, "Unexpected model"
        self.labels = labels
        assert len(labels) == 521 and len(set(labels)) == 521
        self.runtime = Interpreter(model_path=str(path), num_threads=2)
        self.input = self.runtime.get_input_details()[0]["index"]

    def infer(self, pcm):
        pcm = np.asarray(pcm, dtype=np.float32)
        self.runtime.resize_tensor_input(self.input, [len(pcm)], strict=True)
        self.runtime.allocate_tensors()
        self.runtime.set_tensor(self.input, pcm)
        self.runtime.invoke()
        values = [self.runtime.get_tensor(t["index"]) for t in self.runtime.get_output_details()]
        scores = next(t for t in values if t.shape[-1] == 521)
        embedding = next(t for t in values if t.shape[-1] == 1024)
        assert np.isfinite(scores).all() and np.isfinite(embedding).all()
        return scores, embedding

    def representation(self, pcm):
        scores, embedding = self.infer(pcm)
        chosen = [self.labels.index(label) for label in SEMANTIC]
        return (
            np.r_[scores[:, chosen].mean(axis=0), scores[:, chosen].max(axis=0)],
            embedding.mean(axis=0),
            {label: float(scores[:, self.labels.index(label)].max()) for label in SEMANTIC},
        )

    def frames(self, pcm):
        rows = []
        for start in range(0, len(pcm), HOP):
            end = min(start + WINDOW, len(pcm))
            frame = np.zeros(WINDOW, dtype=np.float32)
            frame[:end - start] = pcm[start:end]
            scores, _ = self.infer(frame)
            assert scores.shape == (1, 521)
            rows.append(dict(start=start, end=end, scores=scores[0].tolist()))
            if end == len(pcm):
                break
        return rows


def summarize_frames(frames, start, end, label_index):
    relevant = []
    for frame in frames:
        overlap = max(0, min(end, frame["end"]) - max(start, frame["start"]))
        if overlap and overlap / min(end - start, frame["end"] - frame["start"]) >= .5:
            relevant.append((overlap, frame["scores"][label_index]))
    if not relevant:
        return 0.
    weights, values = np.asarray(relevant).T
    return float(.7 * np.average(values, weights=weights) + .3 * values.max())


def figure(records, waves, references, out):
    selected = ("R002", "R003", "R008", "R010", "R012", "R018")
    indexed = {r["id"]: r for r in records}
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), constrained_layout=True)
    image = None
    for ax, name in zip(axes.flat, selected):
        y = waves[name]
        hz, times, z = signal.stft(y, fs=SR, nperseg=512, noverlap=352,
                                  boundary=None, padded=False, scaling="spectrum")
        db = 20 * np.log10(np.maximum(np.abs(z), 1e-8))
        image = ax.pcolormesh(times, hz / 1000, db, vmin=-100, vmax=-20,
                             shading="auto", cmap="magma")
        event = references[name]["event"]
        start = event["features"]["candidateOffsetMs"] / 1000
        end = start + event["features"]["durationMs"] / 1000
        ax.axvline(start, color="#52d6c7", linestyle="--", linewidth=1.2)
        ax.axvline(end, color="#52d6c7", linestyle="--", linewidth=1.2)
        ax.set(title=f'{name} | human: {indexed[name]["sound_label"]}',
               ylim=(0, 4), xlabel="Time (s)", ylabel="Frequency (kHz)")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="STFT magnitude dB re 1 (shared scale)")
    fig.suptitle("Original exported audio | dashed lines: logged body, approximate AAC alignment",
                 fontsize=13)
    fig.savefig(out / "spectrogram-comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-annotations", type=Path, required=True)
    parser.add_argument("--new-directory", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Private comparison output must be outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    old = [r for r in load_json(args.old_annotations)["records"] if not r["context_required"]]
    annotations = load_json(args.new_directory / "annotations.json")
    references = {r["id"]: r for r in load_json(args.new_directory / "model-reference.json")}
    new = []
    for c in annotations["clips"]:
        if c["status"] != "reviewed":
            continue
        new.append(dict(
            id=c["id"], original_path=str(args.new_directory / c["file"]),
            source_sha256=c["sha256"].lower(), sound_label=c["labels"][0],
            context_required=c["labels"] == ["unclear"], human_note=c["note"],
        ))
    assert not ({r["source_sha256"].lower() for r in old} &
                {r["source_sha256"].lower() for r in new}), "Cross-night source leakage"
    labels = args.labels.read_text(encoding="utf-8").splitlines()
    frozen = FrozenModel(args.model, labels)
    waves, features, vectors, embeddings, diagnostics, all_frames = {}, {}, {}, {}, [], {}
    for r in old + new:
        pcm = decode(r)
        waves[r["id"]] = pcm
        features[r["id"]] = extract_features(pcm)
        semantic, embedding, peaks = frozen.representation(pcm)
        vectors[r["id"]] = {"raw": semantic}
        embeddings[r["id"]] = embedding
        if r in new:
            for view, gain in (("minus6db", 10 ** (-6 / 20)), ("plus6db", 10 ** (6 / 20))):
                actual = min(gain, .99 / max(float(abs(pcm).max()), 1e-12))
                vectors[r["id"]][view] = frozen.representation(pcm * actual)[0]
            event = references[r["id"]]["event"]
            start = round(event["features"]["candidateOffsetMs"] * SR / 1000)
            end = min(len(pcm), start + round(event["features"]["durationMs"] * SR / 1000))
            assert 0 <= start < end <= len(pcm)
            context = frozen.frames(pcm)
            body = frozen.frames(pcm[start:end])
            j = labels.index("Snoring")
            local = summarize_frames(context, start, end, j)
            isolated = summarize_frames(body, 0, end - start, j)
            diagnostics.append(dict(
                id=r["id"], human_label=r["sound_label"], original_type=event["type"],
                original_reason=event["classificationReason"],
                original_snore_summary=event["classScores"].get("Snoring", 0),
                decoded_duration_s=len(pcm) / SR, logged_core_start_s=start / SR,
                logged_core_end_s=end / SR, rms_db=float(20 * np.log10(max(np.sqrt(np.mean(pcm**2)), 1e-12))),
                whole_clip_peak=peaks, context_core_snore=local, isolated_core_snore=isolated,
                minimum_snore=min(local, isolated),
            ))
            all_frames[r["id"]] = dict(context=context, body=body,
                                       core_start=start, core_end=end)
        print(f'Analyzed {r["id"]}', flush=True)
    eligible = [r for r in new if not r["context_required"]]
    old_ids, ids = [r["id"] for r in old], [r["id"] for r in eligible]
    train_y = np.array([r["sound_label"] == "SNORE" for r in old], dtype=int)
    truth = np.array([r["sound_label"] == "snore" for r in eligible], dtype=int)
    results = {}

    def evaluate(name, predicted):
        results[name] = dict(**metrics(truth, predicted, ids),
                             predictions={i: int(p) for i, p in zip(ids, predicted)})

    baseline = [references[i]["event"]["type"] == "SNORE" for i in ids]
    evaluate("stored_final_snore_vs_rest", baseline)
    columns = sorted(features[old_ids[0]])
    for group in ("spectral_shape", "temporal_spectral", "all_new"):
        names = [c for c in columns if c.startswith(GROUPS[group])]
        train = np.array([[features[i][c] for c in names] for i in old_ids])
        test = np.array([[features[i][c] for c in names] for i in ids])
        estimator = model().fit(train, train_y)
        evaluate(f"old_to_new_{group}", estimator.predict(test))
    estimator = model().fit(np.array([vectors[i]["raw"] for i in old_ids]), train_y)
    for view in ("raw", "minus6db", "plus6db"):
        test = np.array([vectors[i][view] for i in ids])
        evaluate(f"old_to_new_semantic_{view}", estimator.predict(test))
    train = np.array([embeddings[i] for i in old_ids])
    test = np.array([embeddings[i] for i in ids])
    train = train / np.maximum(np.linalg.norm(train, axis=1, keepdims=True), 1e-12)
    test = test / np.maximum(np.linalg.norm(test, axis=1, keepdims=True), 1e-12)
    evaluate("old_to_new_embedding_nearest", train_y[np.argmax(test @ train.T, axis=1)])
    # Ablation only: these are not replacements for the app's multilabel/temporal policy.
    lookup = {r["id"]: r for r in diagnostics}
    for field in ("context_core_snore", "isolated_core_snore", "minimum_snore"):
        evaluate(f"probe_{field}_070", [lookup[i][field] >= .7 for i in ids])
    evaluate("probe_whole_peak_070",
             [lookup[i]["whole_clip_peak"]["Snoring"] >= .7 for i in ids])
    write_json(out / "comparison.json", dict(
        protocol={
            "training_ids": old_ids, "test_ids": ids,
            "excluded_unclear": [r["id"] for r in new if r["context_required"]],
            "labels_seen_before_experiment": True, "hyperparameter_search": False,
            "classifier": "old-night StandardScaler + balanced LogisticRegression C=.1",
            "limits": [
                "Selected clips from two nights, not random population data or a blind benchmark.",
                "Whole-playback labels are not precise candidate-body labels.",
                "Stored UNKNOWN counted as not-snore in binary retrieval only; not correct multiclass labels.",
                "Desktop decoded AAC is not original live PCM; window alignment is approximate.",
                "Probe thresholds omit app competition/support/fusion and are not deployable classifiers.",
                "All methods selected before this run; no training on current-night labels.",
            ],
        },
        provenance={
            "script_sha256": digest(__file__), "model_sha256": digest(args.model),
            "old_annotations_sha256": digest(args.old_annotations),
            "new_annotations_sha256": digest(args.new_directory / "annotations.json"),
            "records": [{k: r[k] for k in ("id", "source_sha256")} for r in old + new],
        },
        results=results, clips=diagnostics,
    ))
    write_json(out / "window-evidence.json", dict(labels=labels, clips=all_frames))
    figure(new, waves, references, out)
    lines = [
        "# Cross-night diagnostic comparison", "",
        f"Old night: {len(old)} training examples. New night: {len(eligible)} scored clips; "
        f"excluded: {', '.join(r['id'] for r in new if r['context_required']) or 'none'}.",
        "Exploratory selected sample; not a release-quality or population accuracy estimate.",
        "UNKNOWN is counted as not-snore only for binary retrieval, not as correct classification.",
        "", "| Method | Snore retrieved | Non-snore rejected | Errors |",
        "| --- | --- | --- | --- |",
    ]
    for name, result in results.items():
        lines.append(f'| {name} | {result["snore_detected"]}/{result["snore_total"]} | '
                     f'{result["nonsnore_correct"]}/{result["nonsnore_total"]} | '
                     f'{", ".join(result["errors"])} |')
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
