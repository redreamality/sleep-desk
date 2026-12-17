"""Freeze a verified linear candidate; export arithmetic inference, not a pickled model."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from sklearn.base import clone

from audio_feature_study import extract_features
from optimize_spectral_classifier import candidates, metrics, night_folds
from visual_sound_study import read_json, save_json, sha


def export_linear(fitted, feature_names):
    scaler, logistic = fitted.steps[0][1], fitted.steps[-1][1]
    if logistic.__class__.__name__ != "LogisticRegression":
        raise ValueError("This exporter supports verified linear logistic candidates only")
    if list(logistic.classes_) != [0, 1]:
        raise ValueError("Unexpected class order")
    weights = logistic.coef_[0] / scaler.scale_
    bias = logistic.intercept_[0] - weights @ scaler.mean_
    return dict(format="spectral-linear-v1", feature_names=feature_names,
                weights=weights.tolist(), bias=float(bias),
                positive_class="snore", negative_class="non_snore", threshold=0.,
                scores_are_calibrated_probabilities=False)


def predict_export(model, x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(model["weights"]) or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix")
    return (x @ np.array(model["weights"]) + model["bias"] > model["threshold"]).astype(int)


def selected_features(y, names):
    if not all(name.startswith("hand.") for name in names):
        raise ValueError("Selected candidate requires unsupported feature family")
    values = extract_features(y)
    return np.array([values[name.removeprefix("hand.")] for name in names])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Private output must remain outside repo")
    report = read_json(out / "search-results.json")
    winner = next(r for r in report["candidates"] if r["id"] == report["winner"])
    if winner["metrics"]["f1"] < .8:
        raise ValueError("Development gate not reached")
    if (out / "frozen-candidate.json").exists():
        raise ValueError("Refusing to replace a frozen candidate")
    rows, names = report["rows"], winner["feature_names"]
    cache = read_json(out / "features.json")["features"]
    x = np.array([[cache[r["visual_id"]][n] for n in names] for r in rows])
    y = np.array(report["truth"])
    nights = np.array([r["night"] for r in rows])
    waves = np.load(args.study / "decoded-audio-private.npz")
    if sha(args.study / "decoded-audio-private.npz") != report["decoded_cache_sha256"]:
        raise ValueError("Decoded waveform cache changed")
    for r in rows:
        pcm = waves[r["visual_id"]]
        if hashlib.sha256(pcm.astype("<f8").tobytes()).hexdigest() != r["decoded_sha256"]:
            raise ValueError("Decoded waveform identity differs from search")
        if sha(r["original_path"]).lower() != r["source_sha256"].lower():
            raise ValueError("Original audio changed")
    chosen = candidates()[winner["id"].split("/")[1]]
    variants = {"raw": x}
    for view in ("minus6db", "plus6db", "trim_start_100ms", "trim_end_100ms"):
        vectors = []
        for row in rows:
            pcm = waves[row["visual_id"]]
            if view == "minus6db":
                pcm = pcm * 10 ** (-6 / 20)
            elif view == "plus6db":
                pcm = pcm * min(10 ** (6 / 20), .99 / max(float(abs(pcm).max()), 1e-12))
            elif view == "trim_start_100ms":
                pcm = pcm[1600:]
            else:
                pcm = pcm[:-1600]
            vectors.append(selected_features(pcm, names))
        variants[view] = np.array(vectors)
        print("Extracted stress view", view, flush=True)
    oof = {view: np.full(len(y), -1) for view in variants}
    fold_exports = {}
    for held, train, test in night_folds(nights):
        fitted = clone(chosen).fit(x[train], y[train])
        exported = export_linear(fitted, names)
        fold_exports[held] = exported
        for view, values in variants.items():
            actual = fitted.predict(values[test])
            portable = predict_export(exported, values[test])
            if not np.array_equal(actual, portable):
                raise ValueError("Portable inference differs from sklearn")
            oof[view][test] = actual
        # Reordering samples must not change learned predictions.
        reversed_fit = clone(chosen).fit(x[train[::-1]], y[train[::-1]])
        if not np.array_equal(reversed_fit.predict(x[test]), fitted.predict(x[test])):
            raise ValueError("Unexpected sample-order sensitivity")
    if oof["raw"].tolist() != winner["predictions"]:
        raise ValueError("Winner reproduction failed")
    stress = {view: dict(metrics=metrics(y, prediction), predictions=prediction.tolist(),
                        flipped_ids=[r["id"] for r, a, b in zip(rows, oof["raw"], prediction) if a != b])
              for view, prediction in oof.items()}
    if any(stress[v]["metrics"]["f1"] < .8 for v in ("raw", "minus6db", "plus6db")):
        raise ValueError("Frozen candidate must pass raw and gain-perturbed F1 gate")
    fitted_all = clone(chosen).fit(x, y)
    model = export_linear(fitted_all, names)
    for view in variants.values():
        if not np.array_equal(predict_export(model, view), fitted_all.predict(view)):
            raise ValueError("Final full-development export differs from estimator")
    model.update(
        candidate_id=winner["id"], production_ready=False, feature_extractor_sha256=sha(
            Path(__file__).with_name("audio_feature_study.py")),
        training_source_sha256=[r["source_sha256"] for r in rows],
        search_report_sha256=sha(out / "search-results.json"),
        inference_script_sha256=sha(__file__),
        evaluated_procedure="leave-one-night-out; winner selected on development labels",
        final_fit="all 34 development labels; expansion predictions are prospective",
    )
    save_json(out / "frozen-candidate.json", model)
    save_json(out / "fold-models.json", fold_exports)
    errors = [dict(id=r["id"], night=r["night"], human=int(label), predicted=int(pred),
                   source_sha256=r["source_sha256"])
              for r, label, pred in zip(rows, y, oof["raw"]) if label != pred]
    save_json(out / "frozen-validation.json", dict(
        model_sha256=sha(out / "frozen-candidate.json"), source_sha256=sha(__file__),
        metrics=winner["metrics"], folds=winner["folds"], stress=stress, errors=errors,
        verified_export_predictions=len(rows) * len(variants) * 2,
    ))
    print("FROZEN", winner["id"], winner["metrics"])
    print("MODEL_BYTES", (out / "frozen-candidate.json").stat().st_size)
    print("ERRORS", errors)


if __name__ == "__main__":
    main()
