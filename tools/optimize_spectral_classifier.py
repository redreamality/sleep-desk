"""Bounded model-free spectral development search with session-disjoint predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from audio_feature_study import decode, extract_features
from evaluate_visual_harmonics import harmonic_morphology
from evaluate_visual_sound_rules import morphology, truth_label
from visual_sound_study import read_json, save_json, sha


FEATURE_SETS = {
    "harmonic": ("harmonic.",),
    "temporal_spectral": ("hand.env.", "hand.spec.", "hand.dyn."),
    "handcrafted": ("hand.env.", "hand.spec.", "hand.dyn.", "hand.mfcc.", "hand.harm."),
    "morphology": ("harmonic.", "image."),
    "morphology_temporal": ("harmonic.", "image.", "hand.env.", "hand.spec.", "hand.dyn."),
}


def features(y):
    return {
        **{"hand." + k: v for k, v in extract_features(y).items()},
        **{"harmonic." + k: v for k, v in harmonic_morphology(y).items()},
        **{"image." + k: v for k, v in morphology(y).items()},
    }


def candidates():
    return {
        "logistic_c01": make_pipeline(StandardScaler(), LogisticRegression(
            C=.1, class_weight="balanced", solver="liblinear", random_state=17, max_iter=2000)),
        "logistic_c1": make_pipeline(StandardScaler(), LogisticRegression(
            C=1., class_weight="balanced", solver="liblinear", random_state=17, max_iter=2000)),
        "svm_c1": make_pipeline(StandardScaler(), SVC(C=1., gamma="scale", class_weight="balanced")),
        "svm_c10": make_pipeline(StandardScaler(), SVC(C=10., gamma="scale", class_weight="balanced")),
        "forest": RandomForestClassifier(n_estimators=64, max_depth=3, min_samples_leaf=2,
                                        class_weight="balanced", random_state=17, n_jobs=1),
        "extra_trees": ExtraTreesClassifier(n_estimators=64, max_depth=3, min_samples_leaf=2,
                                          class_weight="balanced", random_state=17, n_jobs=1),
    }


def metrics(y, prediction):
    if len(y) != len(prediction) or not len(y):
        raise ValueError("Metrics require equal nonempty arrays")
    if not set(np.asarray(y).tolist()) <= {0, 1} or not set(np.asarray(prediction).tolist()) <= {0, 1}:
        raise ValueError("Unknown labels or abstentions cannot silently count as negative")
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return dict(n=len(y), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                f1=float(f1_score(y, prediction, zero_division=0)),
                macro_f1=float(f1_score(y, prediction, average="macro", zero_division=0)),
                precision=float(precision_score(y, prediction, zero_division=0)),
                recall=float(recall_score(y, prediction, zero_division=0)))


def night_folds(nights):
    nights = np.asarray(nights)
    if set(nights) != {"old", "new"}:
        raise ValueError("Expected exactly two source nights")
    for held in ("old", "new"):
        yield held, np.flatnonzero(nights != held), np.flatnonzero(nights == held)


def evaluate(x, y, nights, estimator):
    oof = np.full(len(y), -1)
    seen = np.zeros(len(y), dtype=int)
    folds = {}
    for held, train, test in night_folds(nights):
        assert not set(train) & set(test)
        fitted = clone(estimator).fit(x[train], y[train])
        oof[test] = fitted.predict(x[test])
        seen[test] += 1
        folds[held] = dict(train_indices=train.tolist(), test_indices=test.tolist(),
                           metrics=metrics(y[test], oof[test]))
    assert np.all(seen == 1) and np.all(oof >= 0)
    return dict(metrics=metrics(y, oof), folds=folds, predictions=oof.tolist())


def verified_rows(study, old_annotations, new_annotations):
    mapping = read_json(study / "mapping-private.json")
    old = {r["id"]: r for r in read_json(old_annotations)["records"]}
    new = {r["id"]: r for r in read_json(new_annotations)["clips"]}
    old_sessions = {r["source_member"].split("/")[1] for r in old.values()}
    reference = read_json(new_annotations.with_name("model-reference.json"))
    new_sessions = {r["sessionId"] for r in reference}
    if len(old_sessions) != 1 or len(new_sessions) != 1 or old_sessions & new_sessions:
        raise ValueError("Night groups must represent two distinct source sessions")
    valid_new = set(read_json(new_annotations)["labels"])
    rows = []
    seen = set()
    for entry in mapping:
        key = entry["night"], entry["id"]
        if key in seen:
            raise ValueError("Duplicate sample identity")
        seen.add(key)
        if entry["night"] == "old":
            source = old[entry["id"]]
            included = not source["context_required"]
            label, expected_hash = source["sound_label"], source["source_sha256"]
            if included and label not in {"SNORE", "SPEECH", "ABNORMAL", "BED_MOVEMENT", "ENV_NOISE"}:
                raise ValueError("Unmapped old-night label")
        elif entry["night"] == "new":
            source = new[entry["id"]]
            labels = source["labels"]
            if any(label not in valid_new for label in labels):
                raise ValueError("Invalid human label")
            included = source["status"] == "reviewed" and bool(labels) and "unclear" not in labels
            # Multi-label snore presence is explicitly positive; no first-label shortcut.
            label = "snore" if "snore" in labels else (labels[0] if labels else None)
            expected_hash = source["sha256"]
        else:
            raise ValueError("Unknown source night")
        if entry["source_sha256"].lower() != expected_hash.lower():
            raise ValueError("Mapping/audio hash differs from human annotation source")
        if not included:
            continue
        if entry["human_label"] != label:
            raise ValueError("Mapping disagrees with reviewed human annotation")
        rows.append(dict(entry, original_path=str(Path(entry["original_path"]).resolve())))
    rows.sort(key=lambda r: (r["night"], r["id"]))
    if len(rows) != 34 or len({r["source_sha256"].lower() for r in rows}) != len(rows):
        raise ValueError("Frozen development set changed or includes duplicate sources")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--old-annotations", type=Path, required=True)
    parser.add_argument("--new-annotations", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Private output must be outside repo")
    out.mkdir(parents=True, exist_ok=True)
    rows = verified_rows(args.study, args.old_annotations, args.new_annotations)
    waves = np.load(args.study / "decoded-audio-private.npz")
    for r in rows:
        decoded = decode(r)
        cached = waves[r["visual_id"]]
        if not np.array_equal(decoded, cached):
            raise ValueError(f'Decoded cache differs from verified source: {r["id"]}')
        r["decoded_sha256"] = hashlib.sha256(decoded.astype("<f8").tobytes()).hexdigest()
    feature_source = {
        "extractor": sha(Path(__file__).with_name("audio_feature_study.py")),
        "harmonics": sha(Path(__file__).with_name("evaluate_visual_harmonics.py")),
        "morphology": sha(Path(__file__).with_name("evaluate_visual_sound_rules.py")),
        "spectra": sha(Path(__file__).with_name("visual_sound_study.py")),
        "optimizer": sha(__file__),
    }
    cache_path = out / "features.json"
    key = dict(source=feature_source, rows=[(r["visual_id"], r["source_sha256"]) for r in rows])
    signature = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    if cache_path.exists() and read_json(cache_path).get("signature") == signature:
        extracted = read_json(cache_path)["features"]
    else:
        extracted = {}
        for r in rows:
            extracted[r["visual_id"]] = features(waves[r["visual_id"]])
            print("Extracted", r["id"], flush=True)
        save_json(cache_path, dict(signature=signature, source=feature_source, features=extracted))
    y = np.array([truth_label(r) == "snore" for r in rows], dtype=int)
    nights = np.array([r["night"] for r in rows])
    results = []
    names = sorted(extracted[rows[0]["visual_id"]])
    for group, prefixes in FEATURE_SETS.items():
        columns = [n for n in names if n.startswith(prefixes)]
        x = np.array([[extracted[r["visual_id"]][c] for c in columns] for r in rows])
        assert np.isfinite(x).all()
        for name, estimator in candidates().items():
            start = time.perf_counter()
            result = evaluate(x, y, nights, estimator)
            result.update(id=f"{group}/{name}", feature_names=columns,
                          elapsed_seconds=time.perf_counter() - start)
            results.append(result)
            print(result["id"], result["metrics"], flush=True)
    ranked = sorted(results, key=lambda r: (
        r["metrics"]["f1"], min(r["metrics"]["precision"], r["metrics"]["recall"]),
        r["metrics"]["macro_f1"]), reverse=True)
    save_json(out / "search-results.json", dict(
        development_only=True, test_labels_seen_during_selection=True,
        target="snore-positive binary F1 >= .80 on pooled leave-one-night-out predictions",
        script_sha256=sha(__file__), feature_sources=feature_source,
        annotation_snapshot_sha256=sha(args.study / "mapping-private.json"),
        human_annotation_sha256={"old": sha(args.old_annotations), "new": sha(args.new_annotations)},
        decoded_cache_sha256=sha(args.study / "decoded-audio-private.npz"),
        rows=rows, truth=y.tolist(), candidates=ranked, winner=ranked[0]["id"],
        target_met=ranked[0]["metrics"]["f1"] >= .8,
    ))
    print("WINNER", ranked[0]["id"], ranked[0]["metrics"])


if __name__ == "__main__":
    main()
