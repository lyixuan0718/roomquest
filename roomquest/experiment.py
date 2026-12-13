"""比較實驗：同一個場景，三種出題方式各跑 N 次，統計驗證結果（需要 GROQ_API_KEY）。

    python -m roomquest.experiment --scene-dir data/scenes/classroom-b0203 --runs 5

三種方式：
- baseline       ：把整個場景交給模型，一次寫完 game.json（沒有工具、沒有回饋）
- no_reflection  ：候選工具 + 兩階段規劃，但不把錯誤退回修改
- pipeline       ：候選工具 + 兩階段規劃 + 程式驗證回饋（最多修改 2 次）

每次的完整過程存在 logs/experiments/<時間>/，統計結果存在同一資料夾的 summary.json。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from .generate import MODES, run_once
from .planner import DEFAULT_MODEL, PlannerError, make_groq_llm
from .verifier import load_json


def summarise(rows: list[dict]) -> dict[str, dict]:
    table: dict[str, dict] = {}
    for mode in MODES:
        runs = [r for r in rows if r["mode_requested"] == mode]
        if not runs:
            continue
        done = [r for r in runs if not r["error"]]          # 模型呼叫失敗的次數不算進通過率
        ok = [r for r in done if r["passed"]]
        first = Counter(code for r in done for code in r["first_plan_error_codes"])
        final = Counter(code for r in done for code in r["final_error_codes"])
        n = len(done) or 1
        table[mode] = {
            "runs": len(runs), "completed": len(done), "crashed": len(runs) - len(done),
            "passed": len(ok), "pass_rate": round(len(ok) / len(done), 2) if done else None,
            "first_draft_with_errors": sum(1 for r in done if r["first_plan_error_codes"]),
            "avg_api_calls": round(sum(r["api_calls"] for r in done) / n, 2),
            "avg_seconds": round(sum(r["seconds"] for r in done) / n, 1),
            "first_draft_error_codes": dict(first), "final_error_codes": dict(final),
        }
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoomQuest 出題方式比較實驗")
    parser.add_argument("--scene-dir", default="data/scenes/classroom-b0203")
    parser.add_argument("--runs", type=int, default=5, help="每種方式跑幾次")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--remote", action="store_true", help="遠端示範模式：只用照片看得清楚的物品")
    parser.add_argument("--sleep", type=float, default=20.0, help="每次之間暫停幾秒，避免免費額度限流")
    args = parser.parse_args(argv)

    scene = load_json(Path(args.scene_dir) / "scene.json")
    try:
        llm = make_groq_llm(args.model)
    except PlannerError as exc:
        print(exc)
        return 2
    out_dir = Path("logs/experiments") / time.strftime("%Y%m%d-%H%M%S")
    rows = []
    for i in range(args.runs):
        for mode in args.modes:
            result = run_once(scene, llm, mode, model=args.model, remote=args.remote)
            result.save(out_dir / mode)
            row = {"run": i + 1, "mode_requested": mode, **result.summary()}
            rows.append(row)
            print(f"[{i + 1}/{args.runs}] {mode:<14} passed={row['passed']!s:<5} "
                  f"calls={row['api_calls']} first={row['first_plan_error_codes']} final={row['final_error_codes']}"
                  + (f" error={row['error']}" if row["error"] else ""))
            time.sleep(args.sleep)
    summary = {"scene_id": scene["scene_id"], "model": args.model, "runs_per_mode": args.runs, "remote": args.remote,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "by_mode": summarise(rows), "rows": rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["by_mode"], ensure_ascii=False, indent=2))
    print(f"結果：{out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
