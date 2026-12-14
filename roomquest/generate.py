"""用 AI 產生一個新遊戲（需要 GROQ_API_KEY）。

    python -m roomquest.generate --scene-dir data/scenes/classroom-b0203
    python -m roomquest.generate --scene-dir data/scenes/classroom-b0203 --mode baseline

產生的遊戲存到 <場景>/generated/，狀態為「待主持人核准」；生成過程存到 logs/generations/。
主持人預覽與核准：
    python app_player.py --scene-dir <場景> --game generated/<遊戲>.json --preview
    python -m roomquest.approve <場景>/generated/<遊戲>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .planner import DEFAULT_MODEL, GenerationResult, PlannerError, generate, generate_baseline, make_groq_llm
from .verifier import load_json

MODES = ("pipeline", "no_reflection", "baseline")


def run_once(scene: dict, llm, mode: str, n_levels: int = 3, theme: str | None = None,
             model: str = DEFAULT_MODEL, remote: bool = False, style: str = "plain") -> GenerationResult:
    if mode == "baseline":
        return generate_baseline(scene, llm, n_levels, model_name=model, remote=remote)
    return generate(scene, llm, n_levels, max_revisions=0 if mode == "no_reflection" else 2,
                    theme=theme, model_name=model, remote=remote, style=style)


def save_outputs(result: GenerationResult, scene_dir: Path, log_dir: Path) -> tuple[Path | None, Path]:
    trace_path = result.save(log_dir)
    game_path = None
    if result.game is not None:
        game_path = scene_dir / "generated" / f"{result.game['game_id']}.json"
        game_path.parent.mkdir(parents=True, exist_ok=True)
        game_path.write_text(json.dumps(result.game, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return game_path, trace_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoomQuest：AI 出題、程式驗題")
    parser.add_argument("--scene-dir", default="data/scenes/classroom-b0203")
    parser.add_argument("--mode", choices=MODES, default="pipeline")
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--theme", default=None, help="遊戲主題，例如「偵探」「尋寶」")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--log-dir", default="logs/generations")
    parser.add_argument("--style", choices=["plain", "riddle"], default="plain",
                        help="線索風格：plain 直述、riddle 謎語（用比喻、擬人、諧音描述物品）")
    parser.add_argument("--remote", action="store_true", help="只用照片看得清楚的物品出題（遠端示範模式用）")
    args = parser.parse_args(argv)

    scene_dir = Path(args.scene_dir)
    try:
        llm = make_groq_llm(args.model)
    except PlannerError as exc:
        print(exc)
        return 2
    result = run_once(load_json(scene_dir / "scene.json"), llm, args.mode,
                      args.levels, args.theme, args.model, remote=args.remote, style=args.style)
    game_path, trace_path = save_outputs(result, scene_dir, Path(args.log_dir))
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))
    if result.report:
        print(result.report.to_text())
    print(f"生成紀錄：{trace_path}")
    if game_path:
        print(f"遊戲檔：{game_path}（{'通過驗證，待主持人核准' if result.passed else '未通過驗證，不能給玩家'}）")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
