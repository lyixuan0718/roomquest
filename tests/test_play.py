import json
from pathlib import Path

import pytest

from roomquest.play import GameNotApproved, PlayLogger, load_approved_game, new_state, reveal_hint, submit, view

SCENE_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes" / "classroom-b305"
GAME = load_approved_game(SCENE_DIR / "scene.json", SCENE_DIR / "game.json")


def test_full_playthrough_with_hints_and_mistakes(tmp_path):
    logger = PlayLogger(tmp_path)
    state = new_state()
    state, msg, ok = submit(GAME, state, "9", logger)
    assert not ok and state["wrong_total"] == 1
    state = reveal_hint(GAME, state, logger)
    assert view(GAME, state)["hints"] == [GAME["levels"][0]["hints"][0]]
    for answer in ["三張", "7", "五"]:
        state, msg, ok = submit(GAME, state, answer, logger)
        assert ok, msg
    assert state["phase"] == "final" and state["collected"] == ["3", "7", "5"]
    state, msg, ok = submit(GAME, state, "357", logger)
    assert not ok
    state, msg, ok = submit(GAME, state, "375", logger)
    assert ok and state["phase"] == "done"

    summary = view(GAME, state)
    assert summary["hint_total"] == 1 and summary["wrong_total"] == 2
    events = [json.loads(line)["event"] for line in (tmp_path / "classroom-b305-demo.jsonl").read_text().splitlines()]
    assert events[0] == "answer" and events[-1] == "complete"


def test_view_never_contains_unsolved_answers():
    state = new_state()
    for index, level in enumerate(GAME["levels"]):
        shown = json.dumps(view(GAME, state), ensure_ascii=False)
        for later in GAME["levels"][index:]:
            assert f'"{later["answer"]}"' not in shown
        assert GAME["final_code"] not in shown
        state, _, _ = submit(GAME, state, level["answer"])


def test_hint_button_stops_at_last_hint():
    state = new_state()
    for _ in range(10):
        state = reveal_hint(GAME, state)
    assert state["hints"] == len(GAME["levels"][0]["hints"])
    assert view(GAME, state)["hints_left"] == 0


def test_player_refuses_unverified_game(tmp_path):
    bad = json.loads((SCENE_DIR / "game.json").read_text(encoding="utf-8"))
    bad["levels"][2]["answer"] = "9"
    bad_path = tmp_path / "game.json"
    bad_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(GameNotApproved):
        load_approved_game(SCENE_DIR / "scene.json", bad_path)


# ---- B0203：照片提示與遠端示範模式 ---------------------------------------
from roomquest.play import load_scene_photos, total_hints

B0203 = Path(__file__).resolve().parents[1] / "data" / "scenes" / "classroom-b0203"
GAME_B0203 = load_approved_game(B0203 / "scene.json", B0203 / "game.json")


def test_photo_is_the_last_hint():
    state = new_state()
    assert total_hints(GAME_B0203, 0) == 4
    for _ in range(3):
        state = reveal_hint(GAME_B0203, state)
        assert view(GAME_B0203, state)["hint_image"] is None
    assert view(GAME_B0203, state)["next_hint_is_image"]
    state = reveal_hint(GAME_B0203, state)
    image = view(GAME_B0203, state)["hint_image"]
    assert image.endswith("hint_step1.jpg") and Path(image).is_file()
    assert view(GAME_B0203, state)["hints_left"] == 0


def test_hint_image_resets_on_next_level():
    state = new_state()
    for _ in range(4):
        state = reveal_hint(GAME_B0203, state)
    state, _, ok = submit(GAME_B0203, state, "6")
    assert ok and view(GAME_B0203, state)["hint_image"] is None


def test_remote_mode_photos_and_logging(tmp_path):
    photos = load_scene_photos(B0203 / "scene.json")
    assert len(photos) == 12 and all(Path(p).is_file() for p, _ in photos)
    logger = PlayLogger(tmp_path)
    state = new_state("remote")
    state, message, ok = submit(GAME_B0203, state, "9", logger)
    assert not ok and "照片" in message
    record = json.loads((tmp_path / "classroom-b0203-v1.jsonl").read_text().splitlines()[0])
    assert record["mode"] == "remote"


def test_missing_hint_image_is_refused(tmp_path):
    game = json.loads((B0203 / "game.json").read_text(encoding="utf-8"))
    game["levels"][0]["hint_image"] = "photos/not_here.jpg"
    bad = B0203 / "game_missing_image_tmp.json"
    bad.write_text(json.dumps(game, ensure_ascii=False), encoding="utf-8")
    try:
        with pytest.raises(GameNotApproved):
            load_approved_game(B0203 / "scene.json", bad)
    finally:
        bad.unlink()


def test_full_b0203_playthrough():
    state = new_state()
    for answer in ["六", "16", "3"]:
        state, msg, ok = submit(GAME_B0203, state, answer)
        assert ok, msg
    state, msg, ok = submit(GAME_B0203, state, "6163")
    assert ok and state["phase"] == "done"


def test_remote_player_refuses_game_not_visible_in_photos(tmp_path):
    scene = json.loads((B0203 / "scene.json").read_text(encoding="utf-8"))
    for photo in scene["photos"]:
        photo["shows"] = [o for o in photo["shows"] if o != "obj_07"]   # 門牌照片拿掉
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(json.dumps(scene, ensure_ascii=False), encoding="utf-8")
    game_path = tmp_path / "game.json"
    game = json.loads((B0203 / "game.json").read_text(encoding="utf-8"))
    for level in game["levels"]:
        level.pop("hint_image", None)
    game_path.write_text(json.dumps(game, ensure_ascii=False), encoding="utf-8")
    assert load_approved_game(scene_path, game_path)                    # 現場模式可以
    with pytest.raises(GameNotApproved, match="REMOTE_NOT_VISIBLE"):
        load_approved_game(scene_path, game_path, remote=True)


def test_only_photos_folder_is_served():
    """開放整個場景資料夾會讓 game.json（含答案）可從網址下載。"""
    from roomquest.player_ui import media_paths
    paths = [Path(p) for p in media_paths(B0203 / "scene.json")]
    assert paths == [(B0203 / "photos").resolve()]
    assert not any((B0203 / "game.json").resolve().is_relative_to(p) for p in paths)



def test_every_level_shows_a_plain_input_instruction():
    """2026-12-20：玩家不知道要輸入整個號碼還是最後一位；程式固定顯示白話的輸入說明，而且不含答案。"""
    from roomquest.play import load_approved_game, new_state, view
    root = Path(__file__).resolve().parents[1] / "data" / "scenes" / "classroom-b0203"
    game = load_approved_game(root / "scene.json", root / "game.json")
    texts = [game["_input_hints"][lv["step"]] for lv in game["levels"]]
    assert texts[0] == "答案是 1 位數字：找到的號碼或數字的最後一位。"
    assert texts[1] == "答案是一個數字：數一數總共有幾個。"
    state = new_state("remote")
    v = view(game, state)
    assert v["input_hint"] == texts[0]
    for lv, text in zip(game["levels"], texts):
        assert lv["answer"] not in text
