"""Render the already-frozen predictions and comparison; never alter human labels."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visual_sound_study import read_json, save_json, sha, spectra

LABELS = {
    "snore": "鼾声", "SNORE": "鼾声",
    "rustle_contact": "接触/摩擦/翻身声", "BED_MOVEMENT": "床板声/翻身",
    "ABNORMAL": "接触声（旧标注）", "speech": "说话", "SPEECH": "说话",
    "background": "背景/无明显事件", "no_audible_event": "无明显声音",
    "ENV_NOISE": "背景声", "unclear": "无法判断", "SIGH": "叹气（需上下文）",
}
CERTAINTY = {"low": "低", "medium": "中", "high": "高"}


def tree_predict(tree, f):
    node = 0
    while tree["children_left"][node] != -1:
        name = tree["feature_names"][tree["feature"][node]]
        side = "children_left" if f[name] <= tree["threshold"][node] else "children_right"
        node = tree[side][node]
    return tree["class_names"][int(np.argmax(tree["value"][node]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    out = args.study.resolve()
    if out.is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error("Private output must remain outside repository")
    original = read_json(out / "evaluation.json")
    second = read_json(out / "evaluation-v2.json")
    lookup = {r["visual_id"]: r for r in second["clips"]}
    tree = read_json(out / "harmonic-tree-exploratory.json")
    for row in second["clips"]:
        actual = tree_predict(tree, row["features"])
        assert actual == row["tree_old_to_new"], "Portable tree disagrees with sklearn"
        simple = "snore" if row["features"]["salient_peak_count_q95"] > 4.5 else "non_snore"
        assert simple == actual, "Unexpected tree structure; do not claim simplified rule"
    save_json(out / "distilled-rule-exploratory.json", dict(
        production_ready=False, feature="salient_peak_count_q95", operator=">",
        threshold=4.5, positive="snore_candidate", negative="non_snore_or_unclear",
        training="11 old-night human-labeled clips; development only",
        feature_protocol_sha256=sha(out / "rule-v2-protocol.md"),
        equivalent_to_tree_on_all_53_inputs=True,
    ))
    rows = sorted(original["clips"], key=lambda r: (r["night"] != "old", r["id"]))
    lines = [
        "# 全部 53 段频谱视觉判断", "",
        "人工标注不变。先用打乱的 V 编号逐图记录视觉判断，再揭示原编号核对。",
        "之前已见过部分原图和标签，不属于严格盲测。视觉确定度是主观判断，不是概率。",
        "17 条未标注录音仅有预测；2 条人工无法明确判断的录音不计正确率。",
        "背景/无明显事件不代表波形为零。机器列是第二版小树，只预测鼾声与否。",
        "小树用旧晚训练；旧晚行是训练内预测，新晚行才是跨晚评估。",
        "", "| 原编号 | 图编号 | 我的视觉判断 | 视觉确定度 | 你的标注 | 小树预测 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        human = LABELS.get(row["human_label"], row["human_label"]) or "未标注"
        machine = lookup[row["visual_id"]]["tree_old_to_new"]
        lines.append(
            f'| {row["id"]} | {row["visual_id"]} | {LABELS[row["visual_prediction"]]} | '
            f'{CERTAINTY[row["visual_certainty"]]} | {human} | '
            f'{"鼾声候选" if machine == "snore" else "未报鼾声"} |'
        )
    lines += ["", "## 原始图册", ""]
    for page in range(1, 10):
        lines.append(f"- [图册 {page:02}](sheet-{page:02}.png)")
    (out / "all-53-classifications.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Show a success and a visually similar failure, not only favorable examples.
    wanted = ("R013", "D", "R002", "E")
    mapping = {r["id"]: r for r in rows}
    audio = np.load(out / "decoded-audio-private.npz")
    titles = {
        "R013": "R013 | human: snore | visual: snore (match)",
        "D": "D | human: speech | visual: snore (ERROR)",
        "R002": "R002 | human: bed/contact | visual: contact (match)",
        "E": "E | human: snore | visual: speech (ERROR)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), constrained_layout=True)
    for ax, name in zip(axes.flat, wanted):
        hz, times, db = spectra(audio[mapping[name]["visual_id"]])
        contrast = db - np.quantile(db, .2, axis=1, keepdims=True)
        image = ax.pcolormesh(times, hz / 1000, contrast, vmin=0, vmax=20,
                              cmap="viridis", shading="auto")
        ax.set(title=titles[name], ylim=(0, 1.5), xlabel="Seconds", ylabel="kHz")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Within-frequency contrast dB (not loudness)")
    fig.savefig(out / "visual-success-and-failure.png", dpi=140)
    plt.close(fig)
    print("53 portable-tree predictions verified; classification table and figure saved.")


if __name__ == "__main__":
    main()
