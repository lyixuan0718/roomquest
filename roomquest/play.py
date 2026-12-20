"""玩家端的遊戲邏輯（與介面分開，方便測試）。

設計原則：
- 答案只存在伺服器端的 game dict，view() 回傳給介面的資料不含答案。
- 遊玩過程不呼叫 AI；只做 Python 比對與狀態更新。
- 每個動作寫一行 JSONL 紀錄（含遊玩模式），之後當作報告的遊玩數據。

兩種模式：
- onsite（現場）：玩家在教室裡觀察，畫面只有線索。
- remote（遠端示範）：玩家不在現場，畫面多一組教室照片代替現場觀察。
兩種模式的最後一層提示，都是目標物品的局部照片（game.json 的 hint_image）。
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .normalize import answers_match
from .verifier import input_instruction, load_json, verify

MODES = ("onsite", "remote")


class GameNotApproved(Exception):
    """game.json 未通過驗證，或缺少引用的照片，玩家端拒絕載入。"""


APPROVED = "已核准"


def is_approved(game: dict[str, Any]) -> bool:
    """主持人手寫的遊戲沒有 approval 欄位，視為已核准；AI 生成的遊戲必須標記「已核准」。"""
    return game.get("approval", APPROVED) == APPROVED


def load_approved_game(scene_path: str | Path, game_path: str | Path,
                       allow_unapproved: bool = False, remote: bool = False) -> dict[str, Any]:
    """載入給玩家的遊戲：必須通過驗證，且經主持人核准（主持人預覽時 allow_unapproved=True）。
    remote=True（遠端示範模式）時，每一關的答案都必須在場景照片裡看得清楚。"""
    scene, game = load_json(scene_path), load_json(game_path)
    report = verify(scene, game, remote=remote)
    if not report.passed:
        raise GameNotApproved(report.to_text())
    if not allow_unapproved and not is_approved(game):
        raise GameNotApproved(f"這個遊戲尚未經主持人核准（approval：{game.get('approval')}）。"
                              "請先用主持人預覽確認，再執行 scripts/approve_game.py。")
    base = Path(game_path).resolve().parent
    images: dict[int, str] = {}
    for level in game["levels"]:
        if level.get("hint_image"):
            path = base / level["hint_image"]
            if not path.is_file():
                raise GameNotApproved(f"第 {level['step']} 關的提示照片不存在：{path}")
            images[level["step"]] = str(path)
    game["_hint_images"] = images  # 絕對路徑，只在伺服器端使用
    objects = {o["id"]: o for o in scene["objects"]}
    game["_input_hints"] = {lv["step"]: input_instruction(lv, objects.get((lv.get("answer_source") or {}).get("object_id")))
                            for lv in game["levels"]}
    return game


def load_scene_photos(scene_path: str | Path) -> list[tuple[str, str]]:
    """遠端示範模式用的教室照片：[(絕對路徑, 說明)]。"""
    scene = load_json(scene_path)
    base = Path(scene_path).resolve().parent
    photos = []
    for item in scene.get("photos", []):
        path = base / item["file"]
        if not path.is_file():
            raise GameNotApproved(f"場景照片不存在：{path}")
        photos.append((str(path), item.get("caption", "")))
    return photos


def total_hints(game: dict[str, Any], index: int) -> int:
    level = game["levels"][index]
    return len(level["hints"]) + (1 if level["step"] in game.get("_hint_images", {}) else 0)


def new_state(mode: str = "onsite") -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"mode 必須是 {MODES}")
    return {
        "session": uuid.uuid4().hex[:8],
        "mode": mode,
        "phase": "level",          # level → final → done
        "index": 0,                # 目前第幾關（從 0 開始）
        "hints": 0,                # 本關已打開幾層提示（含照片提示）
        "attempts": 0,             # 本關已作答次數
        "hint_total": 0,
        "wrong_total": 0,
        "collected": [],           # 玩家已解出的答案（自己找到的，可以顯示）
        "started": time.time(),
        "finished": None,
    }


def view(game: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """給介面顯示用的資料；刻意不放任何尚未解出的答案。"""
    levels = game["levels"]
    total = len(levels)
    base = {"title": game["title"], "story": game.get("story", ""), "phase": state["phase"],
            "mode": state["mode"], "collected": list(state["collected"]), "total": total,
            "hint_image": None}
    if state["phase"] == "level":
        level = levels[state["index"]]
        text_hints = level["hints"]
        shown_image = state["hints"] > len(text_hints)
        return {**base, "step": level["step"], "clue": level["clue"],
                "input_hint": game.get("_input_hints", {}).get(level["step"], ""),
                "hints": text_hints[: state["hints"]],
                "hint_image": game["_hint_images"].get(level["step"]) if shown_image else None,
                "hints_left": total_hints(game, state["index"]) - state["hints"],
                "next_hint_is_image": state["hints"] == len(text_hints)
                                      and level["step"] in game.get("_hint_images", {})}
    if state["phase"] == "final":
        return {**base, "step": None,
                "clue": "所有關卡都完成了！把取得的數字依序組合，輸入最終密碼。",
                "hints": [], "hints_left": 0, "next_hint_is_image": False}
    elapsed = int((state["finished"] or time.time()) - state["started"])
    return {**base, "step": None, "clue": "", "hints": [], "hints_left": 0, "next_hint_is_image": False,
            "elapsed": elapsed, "hint_total": state["hint_total"], "wrong_total": state["wrong_total"]}


@dataclass
class PlayLogger:
    log_dir: Path | None = None

    def write(self, game: dict[str, Any], state: dict[str, Any], event: str, **data: Any) -> None:
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "game_id": game["game_id"],
                  "session": state["session"], "mode": state["mode"], "event": event,
                  "elapsed_s": round(time.time() - state["started"], 1), **data}
        path = self.log_dir / f"{game['game_id']}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def reveal_hint(game: dict[str, Any], state: dict[str, Any], logger: PlayLogger | None = None) -> dict[str, Any]:
    if state["phase"] != "level":
        return state
    if state["hints"] < total_hints(game, state["index"]):
        state = {**state, "hints": state["hints"] + 1, "hint_total": state["hint_total"] + 1}
        if logger:
            level = game["levels"][state["index"]]
            logger.write(game, state, "hint", step=level["step"], hint_level=state["hints"],
                         image=state["hints"] > len(level["hints"]))
    return state


def submit(game: dict[str, Any], state: dict[str, Any], text: str,
           logger: PlayLogger | None = None) -> tuple[dict[str, Any], str, bool]:
    """回傳（新狀態, 給玩家的回饋, 是否答對）。"""
    text = (text or "").strip()
    if not text:
        return state, "請先輸入答案。", False

    if state["phase"] == "level":
        level = game["levels"][state["index"]]
        correct = answers_match(text, level["answer"])
        attempt = state["attempts"] + 1
        if logger:
            logger.write(game, state, "answer", step=level["step"], attempt=attempt,
                         correct=correct, hints_used=state["hints"], input=text[:30])
        if not correct:
            tip = "再看一次照片" if state["mode"] == "remote" else "再觀察一次現場"
            return ({**state, "attempts": attempt, "wrong_total": state["wrong_total"] + 1},
                    f"答案還不對。{tip}，或打開一層提示。", False)
        collected = state["collected"] + [level["answer"]]
        last = state["index"] == len(game["levels"]) - 1
        next_state = {**state, "collected": collected, "hints": 0, "attempts": 0,
                      "index": state["index"] if last else state["index"] + 1,
                      "phase": "final" if last else "level"}
        return next_state, f"答對了！第 {level['step']} 關取得「{level['answer']}」。", True

    if state["phase"] == "final":
        correct = answers_match(text, game["final_code"])
        if logger:
            logger.write(game, state, "final", correct=correct, input=text[:30])
        if not correct:
            return ({**state, "wrong_total": state["wrong_total"] + 1},
                    "密碼不對。檢查一下數字的順序。", False)
        done = {**state, "phase": "done", "finished": time.time()}
        if logger:
            logger.write(game, done, "complete", hint_total=done["hint_total"], wrong_total=done["wrong_total"])
        return done, "密碼正確，挑戰完成！", True

    return state, "遊戲已經完成，可以按「重新開始」再玩一次。", False
