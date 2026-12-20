"""data/scenes/ 底下的每個場景都必須通過驗證；另用 B0203 真實場景測幾個關鍵情境。"""

import copy
from pathlib import Path

import pytest

from roomquest.verifier import load_json, verify

SCENES = Path(__file__).resolve().parents[1] / "data" / "scenes"
SCENE_DIRS = sorted(p for p in SCENES.iterdir() if (p / "game.json").exists())


@pytest.mark.parametrize("scene_dir", SCENE_DIRS, ids=lambda p: p.name)
def test_every_scene_passes(scene_dir):
    report = verify(load_json(scene_dir / "scene.json"), load_json(scene_dir / "game.json"))
    assert report.passed, report.to_text()


B0203 = SCENES / "classroom-b0203"


def load_b0203():
    return load_json(B0203 / "scene.json"), load_json(B0203 / "game.json")


def test_b0203_white_wall_things_are_ambiguous():
    """只寫「白色的東西」時，鐵箱、板擦機、基地台、布幕盒……都符合。"""
    scene, game = load_b0203()
    game["levels"][1]["references"][0]["constraints"] = {"color": "白色"}
    issue = next(i for i in verify(scene, game).errors if i.code == "AMBIGUOUS_TARGET")
    assert {"obj_02", "obj_03", "obj_04", "obj_10"} <= set(issue.detail["candidates"])


def test_b0203_photo_reading_would_be_caught():
    """照片判讀的 14 條通風孔若沒經過主持人修正，答案 16 會和場景資料對不上。"""
    scene, game = load_b0203()
    vent_box = next(o for o in scene["objects"] if o["id"] == "obj_02")
    vent_box["attributes"]["vertical_vents"] = 14
    assert "ANSWER_MISMATCH" in [i.code for i in verify(scene, game).errors]


def test_b0203_unconfirmed_windows_cannot_be_used():
    scene, game = load_b0203()
    game["levels"][1]["references"] = [{"object_id": "obj_16", "constraints": {"category": "窗戶"}}]
    game["levels"][1]["answer_source"] = {"object_id": "obj_16", "field": "count", "transform": "identity"}
    game["levels"][1]["answer"] = "5"
    assert "UNCONFIRMED_OBJECT" in [i.code for i in verify(scene, game).errors]


def test_b0203_course_schedule_is_dynamic():
    scene, game = load_b0203()
    game["levels"][2]["references"] = [{"object_id": "obj_08", "constraints": {"category": "課程表"}}]
    game["levels"][2]["answer_source"] = {"object_id": "obj_08", "field": "text", "transform": "identity"}
    assert "DYNAMIC_ANSWER" in [i.code for i in verify(scene, game).errors]


# ---- 遠端示範模式：答案必須在照片裡看得清楚 ---------------------------------
def network_jack_level(game):
    game["levels"][2]["references"] = [{"object_id": "obj_14", "constraints": {"region": "黑板下方"}}]
    game["levels"][2]["answer_source"] = {"object_id": "obj_14", "field": "attributes.labels", "transform": "last_digit"}
    game["levels"][2]["clue"] = "黑板下方的面板上有兩個數字，最後一個是多少？"
    return game


def test_b0203_game_is_remote_ready():
    scene, game = load_b0203()
    assert verify(scene, game, remote=True).passed


def test_object_missing_from_photos_fails_only_in_remote_mode():
    scene, game = load_b0203()
    game = network_jack_level(game)
    for photo in scene["photos"]:
        photo["shows"] = [o for o in photo["shows"] if o != "obj_14"]   # 假設沒有黑板下方近拍
    assert verify(scene, game).passed                                    # 現場玩沒問題
    assert "REMOTE_NOT_VISIBLE" in [i.code for i in verify(scene, game, remote=True).errors]


def test_board_bottom_closeup_makes_network_jack_remote_ready():
    scene, game = load_b0203()
    assert verify(scene, network_jack_level(game), remote=True).passed


def test_photo_marking_unknown_object():
    scene, game = load_b0203()
    scene["photos"][0]["shows"] = ["obj_99"]
    assert "UNKNOWN_OBJECT" in [i.code for i in verify(scene, game).errors]


def test_verified_games_have_a_completed_play_log():
    """AGENTS 規則 6：標成「已驗證」的遊戲，logs/plays/ 裡要有完成的遊玩紀錄。"""
    import json
    root = Path(__file__).resolve().parents[1]
    for game_path in (root / "data" / "scenes").glob("*/game.json"):
        game = json.loads(game_path.read_text(encoding="utf-8"))
        if game.get("status") != "已驗證":
            continue
        log = root / "logs" / "plays" / f"{game['game_id']}.jsonl"
        assert log.exists(), f"{game_path} 標成已驗證，但沒有 {log.name}"
        events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert any(e.get("event") == "complete" for e in events), f"{log.name} 沒有完成的遊玩"
