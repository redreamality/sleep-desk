"""Second, explicitly development-only translation of the inspected spectral ridges."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from sklearn.tree import export_text

from evaluate_visual_sound_rules import binary_metrics, estimator, longest_run, truth_label
from visual_sound_study import read_json, save_json, sha, spectra


def harmonic_morphology(y):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite mono audio")
    hz, _, original = spectra(y)
    smooth = ndimage.uniform_filter1d(original, size=9, axis=1, mode="nearest")
    local = smooth - ndimage.median_filter(smooth, size=(9, 1), mode="nearest")
    temporal = smooth - np.median(smooth, axis=1, keepdims=True)
    band = (hz >= 80) & (hz <= 1200)
    bhz, db = hz[band], smooth[band]
    f0_grid = np.arange(60., 221., 5.)
    orders = np.arange(1, 7)
    # Each observed spectral peak may satisfy at most one harmonic per comb.
    combs = f0_grid[:, None] * orders
    counts, pitch, strengths, peaks_total = [], [], [], []
    for t in range(db.shape[1]):
        indices, _ = signal.find_peaks(db[:, t], prominence=4., distance=2)
        valid = (local[band, t][indices] >= 4.) & (temporal[band, t][indices] >= 5.)
        valid &= db[indices, t] >= -110.
        frequencies = bhz[indices[valid]]
        peaks_total.append(len(frequencies))
        if not len(frequencies):
            counts.append(0)
            pitch.append(0.)
            strengths.append(0.)
            continue
        matches = abs(combs[:, :, None] - frequencies[None, None, :]) <= 16.
        score = matches.any(axis=2).sum(axis=1)
        best = int(np.argmax(score))
        counts.append(int(score[best]))
        pitch.append(float(f0_grid[best]))
        strengths.append(float(local[band, t][indices[valid]].mean()))
    counts, pitch, strengths = np.array(counts), np.array(pitch), np.array(strengths)
    stacked = counts >= 3
    consecutive = stacked[1:] & stacked[:-1]
    steps = abs(np.diff(pitch))[consecutive]
    band_power = 10 ** (original[band] / 10)
    broad_power = 10 ** (original[(hz >= 80) & (hz <= 4000)] / 10)
    result = dict(
        harmonic_run_s=longest_run(stacked),
        harmonic_fraction=float(stacked.mean()),
        harmonic_count_max=float(counts.max()),
        harmonic_count_q95=float(np.quantile(counts, .95)),
        salient_peak_count_q95=float(np.quantile(peaks_total, .95)),
        ridge_strength_q95_db=float(np.quantile(strengths, .95)),
        pitch_step_median_hz=float(np.median(steps)) if len(steps) else 0.,
        low_power_share=float(band_power.sum() / max(float(broad_power.sum()), 1e-24)),
    )
    assert all(np.isfinite(v) for v in result.values())
    return result


def rule(f):
    return "snore" if f["harmonic_run_s"] >= .15 else "non_snore_or_unclear"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    out = args.study.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Private output must be outside repository")
    rows = read_json(out / "mapping-private.json")
    waves = np.load(out / "decoded-audio-private.npz")
    for r in rows:
        assert sha(r["original_path"]).lower() == r["source_sha256"].lower()
    features = {r["visual_id"]: harmonic_morphology(waves[r["visual_id"]]) for r in rows}
    names = sorted(next(iter(features.values())))
    values = lambda r: [features[r["visual_id"]][n] for n in names]
    old = [r for r in rows if r["night"] == "old" and truth_label(r) is not None]
    new = [r for r in rows if r["night"] == "new" and truth_label(r) is not None]
    rules = {r["visual_id"]: rule(features[r["visual_id"]]) for r in rows}
    reports = dict(rule_old=binary_metrics(old, rules), rule_new=binary_metrics(new, rules))
    fitted_models, tree_predictions = {}, {}
    for direction, train, test in (("old_to_new", old, new), ("new_to_old", new, old)):
        fitted = estimator().fit([values(r) for r in train],
                                 [int(truth_label(r) == "snore") for r in train])
        fitted_models[direction] = fitted
        prediction = fitted.predict([values(r) for r in rows])
        mapping = {r["visual_id"]: "snore" if p else "non_snore"
                   for r, p in zip(rows, prediction)}
        tree_predictions[direction] = mapping
        reports["tree_" + direction] = binary_metrics(test, mapping)
        (out / f"harmonic-tree-{direction}.txt").write_text(
            export_text(fitted, feature_names=names, decimals=5), encoding="utf-8")
    tree = fitted_models["old_to_new"].tree_
    save_json(out / "harmonic-tree-exploratory.json", dict(
        production_ready=False, feature_names=names, children_left=tree.children_left.tolist(),
        children_right=tree.children_right.tolist(), feature=tree.feature.tolist(),
        threshold=tree.threshold.tolist(), value=tree.value.tolist(),
        class_names=["non_snore", "snore"],
    ))
    stress = {}
    for view, gain in (("minus6db", 10 ** (-6 / 20)), ("plus6db", 10 ** (6 / 20))):
        rp, tp = {}, {}
        for r in new:
            y = waves[r["visual_id"]]
            gain_safe = min(gain, .99 / max(float(abs(y).max()), 1e-12))
            f = harmonic_morphology(y * gain_safe)
            rp[r["visual_id"]] = rule(f)
            p = fitted_models["old_to_new"].predict([[f[n] for n in names]])[0]
            tp[r["visual_id"]] = "snore" if p else "non_snore"
        stress[view] = dict(rule=binary_metrics(new, rp), tree=binary_metrics(new, tp))
    save_json(out / "evaluation-v2.json", dict(
        script_sha256=sha(__file__), protocol_sha256=sha(out / "rule-v2-protocol.md"),
        limitation="Second trial informed by first-trial errors; exploratory development only.",
        reports=reports, stress=stress,
        clips=[dict(id=r["id"], visual_id=r["visual_id"], features=features[r["visual_id"]],
                    fixed_rule=rules[r["visual_id"]],
                    tree_old_to_new=tree_predictions["old_to_new"][r["visual_id"]],
                    tree_new_to_old=tree_predictions["new_to_old"][r["visual_id"]]) for r in rows],
    ))
    print(__import__("json").dumps(dict(reports=reports, stress=stress), indent=2))


if __name__ == "__main__":
    main()
