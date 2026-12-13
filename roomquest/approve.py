"""主持人核准 AI 生成的遊戲：先重新驗證，通過才標記「已核准」。

    python -m roomquest.approve data/scenes/classroom-b0203/generated/<遊戲>.json --by 李怡萱
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .play import APPROVED
from .verifier import load_json, verify


def approve(game_path: str | Path, approver: str, scene_path: str | Path | None = None) -> dict:
    game_path = Path(game_path)
    if scene_path is None:  # generated/<遊戲>.json 的上一層就是場景資料夾
        base = game_path.parent.parent if game_path.parent.name == "generated" else game_path.parent
        scene_path = base / "scene.json"
    game = load_json(game_path)
    remote = bool(game.get("generated_by", {}).get("remote_ready"))
    report = verify(load_json(scene_path), game, remote=remote)
    if not report.passed:
        raise ValueError("驗證沒有通過，不能核准：\n" + report.to_text())
    game["approval"] = APPROVED
    game["approved_by"] = approver
    game["approved_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    game_path.write_text(json.dumps(game, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return game


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="主持人核准遊戲")
    parser.add_argument("game")
    parser.add_argument("--by", required=True, help="核准者姓名")
    parser.add_argument("--scene", default=None)
    args = parser.parse_args(argv)
    try:
        game = approve(args.game, args.by, args.scene)
    except ValueError as exc:
        print(exc)
        return 1
    print(f"已核准：{game['title']}（{args.game}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
