"""每一種錯誤都用「改壞一個地方」的方式測試，確認驗證器真的抓得到。"""

import copy
from pathlib import Path

import pytest

from roomquest.verifier import load_json, verify

SCENE_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes" / "classroom-b305"
SCENE = load_json(SCENE_DIR / "scene.json")
GAME = load_json(SCENE_DIR / "game.json")


def fresh():
    return copy.deepcopy(SCENE), copy.deepcopy(GAME)


def error_codes(report):
    return [issue.code for issue in report.errors]


def test_sample_game_passes():
    report = verify(SCENE, GAME)
    assert report.passed, report.to_text()
    assert set(report.codes()) <= {"MOVABLE_OBJECT", "NAME_LEAK"}


def test_ambiguous_red_object_is_rejected():
    """「窗邊的紅色東西」同時指向水壺與書包。"""
    scene, game = fresh()
    game["levels"][1]["references"][1]["constraints"] = {"region": "窗邊", "color": "紅色"}
    report = verify(scene, game)
    assert "AMBIGUOUS_TARGET" in error_codes(report)
    issue = next(i for i in report.errors if i.code == "AMBIGUOUS_TARGET")
    assert set(issue.detail["candidates"]) == {"obj_03", "obj_04"}
    assert report.failed_steps() == [2]


def test_adding_use_makes_it_unique_again():
    scene, game = fresh()
    game["levels"][1]["references"][1]["constraints"] = {"region": "窗邊", "color": "紅色", "use": "裝水"}
    assert verify(scene, game).passed


def test_clock_hand_cannot_be_answer():
    scene, game = fresh()
    level = game["levels"][0]
    level["references"] = [{"object_id": "obj_06", "constraints": {"category": "時鐘"}}]
    level["answer_source"] = {"object_id": "obj_06", "field": "attributes.hour_hand", "transform": "identity"}
    assert "DYNAMIC_ANSWER" in error_codes(verify(scene, game))


def test_unknown_object():
    scene, game = fresh()
    game["levels"][0]["references"][0]["object_id"] = "obj_99"
    assert "UNKNOWN_OBJECT" in error_codes(verify(scene, game))


def test_unconfirmed_object():
    scene, game = fresh()
    scene["objects"][0]["confirmed"] = False
    assert "UNCONFIRMED_OBJECT" in error_codes(verify(scene, game))


def test_using_a_future_answer_is_a_dependency_error():
    scene, game = fresh()
    game["levels"][1]["references"][0]["constraints"]["count"] = "$step3"
    assert "BAD_DEPENDENCY" in error_codes(verify(scene, game))


def test_previous_answer_must_actually_match_the_scene():
    """第 2 關說椅子數量等於第 1 關答案；若第 1 關答案改成 4，就找不到符合的椅子。"""
    scene, game = fresh()
    scene["objects"][0]["attributes"]["paper_count"] = 4
    game["levels"][0]["answer"] = "4"
    game["final_code"] = "475"
    assert "NO_MATCH" in error_codes(verify(scene, game))


def test_answer_must_come_from_scene_data():
    scene, game = fresh()
    game["levels"][2]["answer"] = "3"
    codes = error_codes(verify(scene, game))
    assert "ANSWER_MISMATCH" in codes
    assert "FINAL_CODE_MISMATCH" in codes


def test_answer_object_must_be_referenced():
    scene, game = fresh()
    game["levels"][0]["answer_source"]["object_id"] = "obj_07"
    assert "ANSWER_SOURCE_NOT_REFERENCED" in error_codes(verify(scene, game))


@pytest.mark.parametrize("actions, expected", [
    (["move"], "UNSAFE_ACTION"),          # 不在白名單
    (["observe", "touch"], "UNSAFE_ACTION"),  # 公告欄標記為不可碰
])
def test_unsafe_actions(actions, expected):
    scene, game = fresh()
    game["levels"][0]["actions"] = actions
    assert expected in error_codes(verify(scene, game))


def test_touch_is_allowed_when_host_marks_object_touchable():
    scene, game = fresh()
    scene["objects"][0]["touchable"] = True
    game["levels"][0]["actions"] = ["observe", "touch"]
    assert verify(scene, game).passed


def test_missing_hints_is_schema_error():
    scene, game = fresh()
    game["levels"][0]["hints"] = []
    assert "SCHEMA_ERROR" in error_codes(verify(scene, game))


def test_steps_must_be_consecutive():
    scene, game = fresh()
    game["levels"][2]["step"] = 5
    assert "BAD_DEPENDENCY" in error_codes(verify(scene, game))


def test_wrong_target():
    scene, game = fresh()
    game["levels"][2]["references"][0]["constraints"] = {"category": "公告欄"}
    assert "WRONG_TARGET" in error_codes(verify(scene, game))


def test_name_leak_is_only_a_warning():
    scene, game = fresh()
    game["levels"][0]["clue"] = "數一數軟木公告欄上釘了幾張紙。"
    report = verify(scene, game)
    assert report.passed
    assert "NAME_LEAK" in [w.code for w in report.warnings if w.step == 1]


def test_feedback_lists_only_failed_levels():
    scene, game = fresh()
    game["levels"][1]["references"][1]["constraints"] = {"region": "窗邊", "color": "紅色"}
    feedback = verify(scene, game).to_feedback()
    assert "第 2 關" in feedback and "AMBIGUOUS_TARGET" in feedback
    assert "第 1 關" not in feedback


# ---- 2026-12-15 交誼廳主持人預覽發現的問題 ----------------------------------------
def _count_level(clue, hints, name="雙聯燈開關", field="attributes.switch_count", value=2):
    scene = copy.deepcopy(SCENE)
    obj = scene["objects"][0]
    obj.update({"name": name, "attributes": dict(obj.get("attributes") or {}, switch_count=value),
                "answer_labels": {field: "開關面板上的按鈕數量"}})
    game = copy.deepcopy(GAME)
    level = game["levels"][0]
    level.update({"clue": clue, "hints": hints, "answer": str(value),
                  "answer_source": {"object_id": obj["id"], "field": field, "transform": "identity"}})
    level["references"][0]["object_id"] = obj["id"]
    return scene, game


def test_counting_answer_written_in_chinese_is_an_error():
    from roomquest.verifier import verify
    scene, game = _count_level("米白的守護者，兩個按鈕相伴，觀察其數量。", ["它有兩個手臂。", "門右側牆壁。", "數一數按鈕。"],
                               name="米白開關")
    codes = [(i.code, i.severity) for i in verify(scene, game).issues if i.step == 1]
    assert ("ANSWER_IN_CLUE", "error") in codes


def test_counting_answer_in_object_name_is_an_error():
    from roomquest.verifier import verify
    scene, game = _count_level("門右側米白色的面板，數數上面有幾個按鈕。", ["門邊。", "標示牌下方。", "數按鈕。"])
    assert "ANSWER_IN_NAME" in [i.code for i in verify(scene, game).errors]


def test_number_words_and_quantity_mentions():
    from roomquest.verifier import number_words, quantity_mentions
    assert {"2", "二", "兩", "雙"} <= number_words(2) and "十六" in number_words(16) and "十" in number_words(10)
    assert quantity_mentions("四把鑰匙排成列", 4) == ["四把"]
    assert quantity_mentions("第三關：找到白色面板", 3) == []          # 「第三」不是數量
    assert quantity_mentions("共 16 個孔", 16) == ["16 個"]


def test_left_right_in_clue_is_a_warning():
    game = copy.deepcopy(GAME)
    game["levels"][0]["hints"][0] = "在門的右邊。"
    issues = [i for i in verify(SCENE, game).issues if i.code == "DIRECTION_WORD"]
    assert issues and issues[0].severity == "warning" and issues[0].step == 1


def test_same_object_in_two_levels_is_an_error():
    game = copy.deepcopy(GAME)
    game["levels"][1]["answer_source"] = dict(game["levels"][0]["answer_source"])
    assert "REPEATED_OBJECT" in [i.code for i in verify(SCENE, game).errors]


def test_hint_that_writes_the_answer_is_flagged():
    b0203 = load_json(SCENE_DIR.parent / "classroom-b0203" / "scene.json")
    game = copy.deepcopy(load_json(SCENE_DIR.parent / "classroom-b0203" / "game.json"))
    game["levels"][2]["hints"][1] = "在前門外，深灰色的門牌上寫有 B0203 的字樣。"   # 答案是 3（最後一位）
    codes = [(i.code, i.step) for i in verify(b0203, game).warnings]
    assert ("ANSWER_IN_CLUE", 3) in codes


def test_hidden_target_needs_a_plain_location():
    """2026-12-20 玩家 B：目標很小、線索又含糊，就毫無頭緒。"""
    from roomquest.verifier import location_in_text
    assert location_in_text("黑板下方", "黑板正下方牆上的米色面板")
    assert not location_in_text("黑板下方", "黑板腳下的米色小門")
    assert location_in_text("講桌", "講桌上有一張小紙條")
    b0203 = load_json(SCENE_DIR.parent / "classroom-b0203" / "scene.json")
    old = load_json(SCENE_DIR.parent / "classroom-b0203" / "generated" / "classroom-b0203-gen-20261220-032922.json")
    new = load_json(SCENE_DIR.parent / "classroom-b0203" / "generated" / "classroom-b0203-gen-20261220-075107.json")
    assert ("VAGUE_HIDDEN_TARGET", 1) in [(i.code, i.step) for i in verify(b0203, old, remote=True).warnings]
    assert "VAGUE_HIDDEN_TARGET" not in [i.code for i in verify(b0203, new, remote=True).issues]


def test_every_clue_states_where_to_look():
    """主持人：玩家可能不知道「投影布幕盒」是什麼，也不知道它會在黑板上方。"""
    from roomquest.verifier import location_in_text
    assert location_in_text("黑板右上角", "黑板上唯一一張粉紅色的紙")   # 不能用左右，只要求地標
    assert location_in_text("前門外", "站在入口外的深灰色牌子")
    assert location_in_text("黑板牆", "黑板上寫著的字")
    b0203 = load_json(SCENE_DIR.parent / "classroom-b0203" / "scene.json")
    old = load_json(SCENE_DIR.parent / "classroom-b0203" / "generated" / "classroom-b0203-gen-20261220-032922.json")
    warned = [(i.code, i.step) for i in verify(b0203, old, remote=True).warnings]
    assert ("CLUE_NO_LOCATION", 2) in warned and ("CLUE_NO_LOCATION", 1) not in warned  # 第 1 關已報 VAGUE_HIDDEN_TARGET
