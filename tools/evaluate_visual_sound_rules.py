"""One frozen model-free rule trial plus a small cross-night morphology tree."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from sklearn.tree import DecisionTreeClassifier, export_text

from visual_sound_study import read_json, save_json, sha, spectra

DT = .01


def longest_run(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(lengths.max() * DT) if len(lengths) else 0.


def morphology(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite nonempty mono samples")
    hz, _, db = spectra(y)
    low = (hz >= 80) & (hz <= 1200)
    band = (hz >= 80) & (hz <= 4000)
    selected = db[low]
    foreground = selected - np.quantile(selected, .2, axis=1, keepdims=True)
    peaks = np.zeros_like(selected, dtype=bool)
    for t in range(selected.shape[1]):
        locations, _ = signal.find_peaks(selected[:, t], prominence=4.)
        valid = (foreground[locations, t] >= 5.) & (selected[locations, t] >= -110.)
        valid &= selected[locations, t] >= selected[:, t].max() - 35.
        peaks[locations[valid], t] = True
    neighborhood = ndimage.maximum_filter1d(peaks.astype(float), size=3, axis=0)
    persistence = ndimage.uniform_filter1d(neighborhood, size=9, axis=1,
                                          mode="constant", cval=0.)
    stable = peaks & (persistence >= .6)
    counts = stable.sum(axis=0)
    stacked = counts >= 2
    power = 10 ** (db / 10)
    low_energy = power[low].sum(axis=0)
    band_energy = power[band].sum(axis=0)
    share = float(low_energy.sum() / max(float(band_energy.sum()), 1e-24))
    wide = db[band]
    jump = np.median(np.diff(wide, axis=1), axis=0)
    jumps = np.maximum(jump, 0.) if jump.size else np.zeros(1)
    envelope = 10 * np.log10(np.maximum(low_energy, 1e-24))
    norm = power[band] / np.maximum(band_energy, 1e-24)
    centroid = (norm * hz[band, None]).sum(axis=0)
    active = foreground >= 5.
    widths = active.sum(axis=0) * (hz[1] - hz[0])
    features = dict(
        stack_longest_s=longest_run(stacked),
        stack_fraction=float(stacked.mean()),
        stable_ridge_q95=float(np.quantile(counts, .95)),
        raw_ridge_q95=float(np.quantile(peaks.sum(axis=0), .95)),
        low_share=share,
        low_gain_q95_db=float(np.quantile(envelope, .95) - np.quantile(envelope, .2)),
        broadband_jump_max_db=float(jumps.max()),
        broadband_jump_fraction=float(np.mean(jumps >= 6.)),
        stable_pixel_fraction=float(stable.mean()),
        foreground_width_q90_hz=float(np.quantile(widths, .9)),
        low_envelope_span_db=float(np.quantile(envelope, .9) - np.quantile(envelope, .1)),
        centroid_std_hz=float(centroid.std()),
    )
    assert all(np.isfinite(v) for v in features.values())
    return features


def fixed_rule(features):
    if features["stack_longest_s"] >= .18 and features["low_share"] >= .65:
        return "snore"
    if features["broadband_jump_max_db"] >= 6.:
        return "rustle_contact"
    return "background_or_unclear"


def truth_label(row):
    if row["uncertain"] or row["human_label"] is None:
        return None
    return {
        "SNORE": "snore", "SPEECH": "speech", "ABNORMAL": "rustle_contact",
        "BED_MOVEMENT": "rustle_contact", "ENV_NOISE": "background",
        "no_audible_event": "background",
    }.get(row["human_label"], row["human_label"])


def binary_metrics(rows, predictions):
    result = dict(total=len(rows), snore_total=0, snore_found=0, non_snore_total=0,
                  false_snore=0, missed_snore=[], false_snore_ids=[])
    for row in rows:
        positive = truth_label(row) == "snore"
        predicted = predictions[row["visual_id"]] == "snore"
        result["snore_total" if positive else "non_snore_total"] += 1
        if positive and predicted:
            result["snore_found"] += 1
        if positive and not predicted:
            result["missed_snore"].append(row["id"])
        if not positive and predicted:
            result["false_snore"] += 1
            result["false_snore_ids"].append(row["id"])
    return result


def estimator():
    return DecisionTreeClassifier(max_depth=3, min_samples_leaf=2,
                                  class_weight="balanced", random_state=17)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    out = args.study.resolve()
    repo = Path(__file__).resolve().parents[1]
    if out.is_relative_to(repo):
        parser.error("Private evaluation output must remain outside repository")
    rows = read_json(out / "mapping-private.json")
    visual = list(csv.DictReader((out / "visual-predictions.csv").open(encoding="utf-8")))
    assert len(visual) == len(rows) == 53
    assert {r["visual_id"] for r in visual} == {r["visual_id"] for r in rows}
    prediction_hash = sha(out / "visual-predictions.csv")
    npz = np.load(out / "decoded-audio-private.npz")
    # Recheck original sources even though this pass uses cached decoded waveforms.
    for row in rows:
        assert sha(row["original_path"]).lower() == row["source_sha256"].lower()
    vectors = {r["visual_id"]: morphology(npz[r["visual_id"]]) for r in rows}
    names = sorted(next(iter(vectors.values())))
    values = lambda r: [vectors[r["visual_id"]][name] for name in names]
    visual_predictions = {r["visual_id"]: r["prediction"] for r in visual}
    visual_notes = {r["visual_id"]: r for r in visual}
    rule_predictions = {r["visual_id"]: fixed_rule(vectors[r["visual_id"]]) for r in rows}
    labeled = [r for r in rows if truth_label(r) is not None]
    old = [r for r in labeled if r["night"] == "old"]
    new = [r for r in labeled if r["night"] == "new"]
    assert len(old) == 11 and len(new) == 23
    reports = {}
    for name, subset in (("old", old), ("new", new), ("all_labeled", labeled)):
        reports["visual_" + name] = dict(
            **binary_metrics(subset, visual_predictions),
            coarse_exact=sum(truth_label(r) == visual_predictions[r["visual_id"]] for r in subset),
            abstentions=[r["id"] for r in subset if visual_predictions[r["visual_id"]] == "unclear"],
        )
        reports["fixed_rule_" + name] = binary_metrics(subset, rule_predictions)
    predictions_by_direction = {}
    old_tree = None
    for direction, train, test in (("old_to_new", old, new), ("new_to_old", new, old)):
        fitted = estimator().fit([values(r) for r in train],
                                  [int(truth_label(r) == "snore") for r in train])
        predicted = fitted.predict([values(r) for r in rows])
        mapping = {r["visual_id"]: "snore" if p else "non_snore"
                   for r, p in zip(rows, predicted)}
        predictions_by_direction[direction] = mapping
        reports["tree_" + direction] = binary_metrics(test, mapping)
        (out / f"tree-{direction}.txt").write_text(
            export_text(fitted, feature_names=names, decimals=5), encoding="utf-8")
        if direction == "old_to_new":
            old_tree = fitted
            # JSON representation, no pickled interpreter or pretrained acoustic model.
            tree = fitted.tree_
            save_json(out / "tiny-tree-exploratory.json", dict(
                feature_names=names, children_left=tree.children_left.tolist(),
                children_right=tree.children_right.tolist(), feature=tree.feature.tolist(),
                threshold=tree.threshold.tolist(), value=tree.value.tolist(),
                class_names=["non_snore", "snore"], source="old-night human labels only",
                production_ready=False,
            ))
    stress = {}
    for view in ("minus6db", "plus6db", "trim_start_100ms", "trim_end_100ms"):
        rp, tp = {}, {}
        for r in new:
            y = npz[r["visual_id"]]
            if view == "minus6db":
                y = y * 10 ** (-6 / 20)
            elif view == "plus6db":
                y = y * min(10 ** (6 / 20), .99 / max(float(abs(y).max()), 1e-12))
            elif view == "trim_start_100ms":
                y = y[1600:]
            else:
                y = y[:-1600]
            f = morphology(y)
            rp[r["visual_id"]] = fixed_rule(f)
            p = old_tree.predict([[f[n] for n in names]])[0]
            tp[r["visual_id"]] = "snore" if p else "non_snore"
        stress[view] = dict(rule=binary_metrics(new, rp), tree=binary_metrics(new, tp))
    details = [dict(
        id=r["id"], visual_id=r["visual_id"], night=r["night"],
        human_label=r["human_label"], eligible=truth_label(r) is not None,
        visual_prediction=visual_predictions[r["visual_id"]],
        visual_certainty=visual_notes[r["visual_id"]]["certainty"],
        visual_reason=visual_notes[r["visual_id"]]["reason"],
        fixed_rule=rule_predictions[r["visual_id"]],
        tree_old_to_new=predictions_by_direction["old_to_new"][r["visual_id"]],
        tree_new_to_old=predictions_by_direction["new_to_old"][r["visual_id"]],
        features=vectors[r["visual_id"]],
    ) for r in rows]
    save_json(out / "evaluation.json", dict(
        provenance=dict(script_sha256=sha(__file__), visual_predictions_sha256=prediction_hash,
                        figure_script_sha256=sha(Path(__file__).with_name("visual_sound_study.py")),
                        protocol_sha256=sha(out / "rule-protocol-before-unmask.md")),
        limitation="Exploratory visual design saw all input images and prior source labels; not independent validation.",
        reports=reports, stress=stress, clips=details,
    ))
    assert sha(out / "visual-predictions.csv") == prediction_hash
    print(json.dumps(dict(reports=reports, stress=stress), indent=2))


if __name__ == "__main__":
    main()
