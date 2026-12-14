"""從比較實驗的原始紀錄畫報告用的圖（不修改紀錄）。

用法：python docs/figures/make_experiment_figure.py logs/experiments/20261213-233240
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for name in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK SC"]:
    if any(name in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break

TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
PASS, BLOCK = "#257de0", "#f47230"
MODES = [("pipeline", "pipeline\n（規劃→驗證→寫作＋反思）"),
         ("no_reflection", "no_reflection\n（同上，但不退回修改）"),
         ("baseline", "baseline\n（整份場景交給 AI 一次寫完）")]

exp = Path(sys.argv[1])
summary = json.loads((exp / "summary.json").read_text(encoding="utf-8"))
rows = summary["rows"]

passed, blocked, codes, leaks = {}, {}, {}, {}
for key, _ in MODES:
    mode_rows = [r for r in rows if r["mode"].replace("pipeline_", "") == key or r["mode"] == key]
    done = [r for r in mode_rows if not r.get("error")]
    passed[key] = sum(r["passed"] for r in done)
    blocked[key] = len(done) - passed[key]
    c = Counter()
    for r in done:
        if not r["passed"]:
            c.update(set(r["final_error_codes"]))
    codes[key] = c
    leaks[key] = sum(r["final_warning_codes"].count("NAME_LEAK") for r in done) / max(len(done), 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1.7, 1]})
fig.patch.set_facecolor("white")
labels = [lab for _, lab in MODES]
y = list(range(len(MODES)))[::-1]

for yi, (key, _) in zip(y, MODES):
    p, b = passed[key], blocked[key]
    ax1.barh(yi, p, height=0.5, color=PASS, edgecolor="white", linewidth=2)
    if b:
        ax1.barh(yi, b, left=p, height=0.5, color=BLOCK, edgecolor="white", linewidth=2)
    ax1.text(p / 2, yi, f"通過 {p}", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    if b:
        ax1.text(p + b / 2, yi, f"擋下 {b}", ha="center", va="center", color=TEXT, fontsize=10, fontweight="bold")
        ax1.text(p + b + 0.12, yi, "\n".join(sorted(codes[key])), ha="left", va="center",
                 color=TEXT2, fontsize=8.5)
ax1.set_yticks(y, labels, fontsize=9, color=TEXT)
ax1.set_xlim(0, 7.6)
ax1.set_xticks(range(0, 6))
ax1.set_xlabel("遊戲數（每種方式 5 次，全部跑完）", color=TEXT2, fontsize=9)
ax1.set_title("驗證器判定：通過／擋下", loc="left", color=TEXT, fontsize=11)

vals = [leaks[k] for k, _ in MODES]
ax2.barh(y, vals, height=0.5, color=PASS)
for yi, v in zip(y, vals):
    ax2.text(v + 0.1, yi, f"{v:.1f}", va="center", color=TEXT, fontsize=10)
ax2.set_yticks(y, [k for k, _ in MODES], fontsize=9, color=TEXT)
ax2.set_xlim(0, max(vals) * 1.25)
ax2.set_xlabel("每個遊戲平均 NAME_LEAK 警告數", color=TEXT2, fontsize=9)
ax2.set_title("線索直接說出物品名稱（越少越像謎題）", loc="left", color=TEXT, fontsize=11)

for ax in (ax1, ax2):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

fig.text(0.01, 0.01, f"資料：{exp.as_posix()}，模型 {summary['model']}，B0203 遠端模式。n=5，差異僅供參考。",
         color=TEXT2, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = Path(__file__).with_name("experiment-2026-12-14.png")
fig.savefig(out, dpi=200)
print(out)
