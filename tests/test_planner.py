"""Planner 測試：用寫好的假回覆代替真的模型，確認流程、回饋與防呆都正確。"""

import json
from pathlib import Path

import pytest

from roomquest.planner import (PlannerError, build_candidates, generate, generate_baseline,
                               parse_json_reply)
from roomquest.verifier import load_json, object_matches

SCENE = load_json(Path(__file__).resolve().parents[1] / "data" / "scenes" / "classroom-b0203" / "scene.json")


class ScriptedLLM:
    """依序回傳預先寫好的回覆，並記錄每次呼叫。"""

    model = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, system, user, temperature):
        self.calls.append({"system": system, "user": user, "temperature": temperature})
        if not self.replies:
            raise AssertionError("模型被呼叫的次數超過預期")
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


GOOD_PLAN = {"levels": [
    {"step": 1, "object_id": "obj_01", "constraints": {"color": "粉紅色"},
     "answer_field": "attributes.extension", "transform": "last_digit", "actions": ["observe", "read"]},
    {"step": 2, "object_id": "obj_02", "constraints": {"region": "窗邊角落"},
     "answer_field": "attributes.vertical_vents", "transform": "identity", "actions": ["observe", "count"]},
    {"step": 3, "object_id": "obj_07", "constraints": {"use": "標示教室"},
     "answer_field": "attributes.room", "transform": "last_digit", "actions": ["observe", "read"]},
]}

GOOD_TEXT = {"title": "B0203 密碼", "story": "只要觀察，不要觸碰設備。", "levels": [
    {"step": 1, "clue": "找到黑板上那張粉紅色的紙，讀出分機號碼的最後一個數字。", "hints": ["在黑板上", "靠近窗邊的角落", "看括號裡的分機"]},
    {"step": 2, "clue": "窗邊角落高處的白色箱子，側面有幾條直的通風孔？", "hints": ["往窗邊看", "抬頭", "上下兩排加起來"]},
    {"step": 3, "clue": "離開前，看前門外標示教室的牌子，最後一個數字是什麼？", "hints": ["在教室外", "前門旁的牆", "看教室編號"]},
]}


def plan_with(step, **changes):
    plan = json.loads(json.dumps(GOOD_PLAN))
    plan["levels"][step - 1].update(changes)
    return plan


# ---- 工具：候選物品 ---------------------------------------------------------
def test_candidates_exclude_dynamic_unconfirmed_and_answerless():
    ids = {c["object_id"] for c in build_candidates(SCENE)}
    assert {"obj_01", "obj_02", "obj_07"} <= ids
    assert "obj_08" not in ids   # 課程表：dynamic
    assert "obj_11" not in ids   # 黑板：dynamic
    assert "obj_16" not in ids   # 窗戶：未確認
    assert "obj_05" not in ids   # 講桌：沒有可當答案的欄位


def test_every_candidate_constraint_set_is_really_unique():
    objects = {o["id"]: o for o in SCENE["objects"]}
    confirmed = [o for o in SCENE["objects"] if o["confirmed"]]
    for cand in build_candidates(SCENE):
        for constraints in cand["unique_constraints"]:
            matches = [o["id"] for o in confirmed
                       if all(object_matches(o, k, v, objects) for k, v in constraints.items())]
            assert matches == [cand["object_id"]], (cand["object_id"], constraints, matches)


def test_candidates_do_not_reveal_answers():
    text = json.dumps(build_candidates(SCENE), ensure_ascii=False)
    assert "5036" not in text and '"answer"' not in text


# ---- 主流程 ---------------------------------------------------------------
def test_happy_path_two_calls_and_code_computes_answers():
    llm = ScriptedLLM(GOOD_PLAN, GOOD_TEXT)
    result = generate(SCENE, llm)
    assert result.passed, result.report.to_text()
    assert result.api_calls == 2 and result.plan_revisions == 0
    assert [lv["answer"] for lv in result.game["levels"]] == ["6", "16", "3"]
    assert result.game["final_code"] == "6163"
    assert result.game["status"] == "測試中" and result.game["approval"] == "待主持人核准"
    assert "5036" not in llm.calls[0]["user"]          # 規劃階段看不到答案數值


def test_reflection_fixes_only_the_failed_level():
    bad = plan_with(2, constraints={"color": "白色"})                 # 白色物品不只一個
    revised = plan_with(2, constraints={"region": "窗邊角落"})
    revised["levels"][0]["object_id"] = "obj_06"                      # 模型偷改了已通過的第 1 關
    llm = ScriptedLLM(bad, revised, GOOD_TEXT)
    result = generate(SCENE, llm)
    assert result.first_plan_codes == ["AMBIGUOUS_TARGET"]
    assert result.plan_revisions == 1 and result.passed
    assert result.game["levels"][0]["references"][0]["object_id"] == "obj_01"   # 第 1 關保留原樣
    assert "第 2 關" in llm.calls[1]["user"] and "AMBIGUOUS_TARGET" in llm.calls[1]["user"]


def test_no_reflection_keeps_the_error():
    llm = ScriptedLLM(plan_with(2, constraints={"color": "白色"}), GOOD_TEXT)
    result = generate(SCENE, llm, max_revisions=0)
    assert result.mode == "pipeline_no_reflection"
    assert not result.passed and "AMBIGUOUS_TARGET" in result.summary()["final_error_codes"]
    assert result.api_calls == 2


def test_dynamic_answer_is_caught_and_revised():
    bad = plan_with(3, object_id="obj_08", constraints={"region": "前門外"},
                    answer_field="text", transform="identity")
    llm = ScriptedLLM(bad, GOOD_PLAN, GOOD_TEXT)
    result = generate(SCENE, llm)
    assert "DYNAMIC_ANSWER" in result.first_plan_codes and result.passed


def test_invalid_json_is_retried_once():
    llm = ScriptedLLM("我覺得可以這樣設計：第一關……", GOOD_PLAN, GOOD_TEXT)
    result = generate(SCENE, llm)
    assert result.passed and result.api_calls == 3
    assert result.trace[0]["parsed"] is False


def test_two_invalid_replies_stop_with_a_clear_error():
    result = generate(SCENE, ScriptedLLM("不是 JSON", "還是不是"))
    assert not result.passed and "合法 JSON" in result.error


def test_missing_clue_triggers_one_rewrite():
    partial = json.loads(json.dumps(GOOD_TEXT))
    partial["levels"] = partial["levels"][:2]
    llm = ScriptedLLM(GOOD_PLAN, partial, {"levels": [GOOD_TEXT["levels"][2]]})
    result = generate(SCENE, llm)
    assert result.passed and result.write_revisions == 1
    assert "第 [3] 關" in llm.calls[2]["user"]


def test_clue_containing_answer_is_rewritten():
    leaky = json.loads(json.dumps(GOOD_TEXT))
    leaky["levels"][1]["clue"] = "白色箱子上有 16 條通風孔，你數得到嗎？"
    fixed = {"levels": [GOOD_TEXT["levels"][1]]}
    result = generate(SCENE, ScriptedLLM(GOOD_PLAN, leaky, fixed))
    assert result.passed and result.write_revisions == 1
    assert "16" not in result.game["levels"][1]["clue"]


def test_too_few_candidates():
    tiny = json.loads(json.dumps(SCENE))
    for obj in tiny["objects"]:
        if obj["id"] not in {"obj_01", "obj_02"}:
            obj["confirmed"] = False
    result = generate(tiny, ScriptedLLM())
    assert "不足 3 關" in result.error


def test_trace_is_saved_without_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_this_must_not_appear")
    result = generate(SCENE, ScriptedLLM(GOOD_PLAN, GOOD_TEXT))
    path = result.save(tmp_path)
    saved = path.read_text(encoding="utf-8")
    assert "gsk_this_must_not_appear" not in saved
    assert json.loads(saved)["summary"]["passed"] is True


# ---- 對照組 ---------------------------------------------------------------
def test_baseline_is_verified_and_errors_are_recorded():
    game = {"title": "t", "story": "s", "final_code": "6153", "final_code_from": [1, 2, 3], "levels": [
        {"step": 1, "clue": "粉紅色的紙", "references": [{"object_id": "obj_01", "constraints": {"color": "粉紅色"}}],
         "actions": ["observe", "read"], "answer_type": "number", "answer": "6",
         "answer_source": {"object_id": "obj_01", "field": "attributes.extension", "transform": "last_digit"},
         "hints": ["h"]},
        {"step": 2, "clue": "白色的東西", "references": [{"object_id": "obj_02", "constraints": {"color": "白色"}}],
         "actions": ["observe", "count"], "answer_type": "number", "answer": "15",
         "answer_source": {"object_id": "obj_02", "field": "attributes.vertical_vents", "transform": "identity"},
         "hints": ["h"]},
        {"step": 3, "clue": "門牌", "references": [{"object_id": "obj_07", "constraints": {"use": "標示教室"}}],
         "actions": ["observe", "read"], "answer_type": "number", "answer": "3",
         "answer_source": {"object_id": "obj_07", "field": "attributes.room", "transform": "last_digit"},
         "hints": ["h"]}]}
    result = generate_baseline(SCENE, ScriptedLLM(game))
    codes = result.summary()["final_error_codes"]
    assert not result.passed and result.api_calls == 1
    assert {"AMBIGUOUS_TARGET", "ANSWER_MISMATCH"} <= set(codes)


def test_parse_json_reply_accepts_code_fences():
    assert parse_json_reply('好的：\n```json\n{"levels": []}\n```') == {"levels": []}
    with pytest.raises(PlannerError):
        parse_json_reply('{"levels": [}')


# ---- 主持人核准與實驗統計 ---------------------------------------------------
from roomquest.approve import approve
from roomquest.experiment import summarise
from roomquest.generate import run_once, save_outputs
from roomquest.play import GameNotApproved, load_approved_game

B0203_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes" / "classroom-b0203"


def make_scene_copy(tmp_path):
    scene_dir = tmp_path / "classroom-b0203"
    scene_dir.mkdir()
    (scene_dir / "scene.json").write_text((B0203_DIR / "scene.json").read_text(encoding="utf-8"), encoding="utf-8")
    import shutil
    shutil.copytree(B0203_DIR / "photos", scene_dir / "photos")   # AI 出的題也有照片提示
    return scene_dir


def test_generated_game_needs_host_approval(tmp_path):
    scene_dir = make_scene_copy(tmp_path)
    result = run_once(SCENE, ScriptedLLM(GOOD_PLAN, GOOD_TEXT), "pipeline")
    game_path, trace_path = save_outputs(result, scene_dir, tmp_path / "logs")
    assert game_path.parent.name == "generated" and trace_path.exists()
    with pytest.raises(GameNotApproved, match="尚未經主持人核准"):
        load_approved_game(scene_dir / "scene.json", game_path)
    assert load_approved_game(scene_dir / "scene.json", game_path, allow_unapproved=True)  # 主持人預覽
    approve(game_path, "測試主持人")
    assert load_approved_game(scene_dir / "scene.json", game_path)["approved_by"] == "測試主持人"


def test_failed_game_cannot_be_approved(tmp_path):
    scene_dir = make_scene_copy(tmp_path)
    result = run_once(SCENE, ScriptedLLM(plan_with(2, constraints={"color": "白色"}), GOOD_TEXT), "no_reflection")
    game_path, _ = save_outputs(result, scene_dir, tmp_path / "logs")
    with pytest.raises(ValueError, match="不能核准"):
        approve(game_path, "測試主持人")


def test_experiment_summary_counts():
    rows = [
        {"mode_requested": "baseline", "passed": False, "first_plan_error_codes": ["ANSWER_MISMATCH"],
         "final_error_codes": ["ANSWER_MISMATCH"], "api_calls": 1, "seconds": 2.0, "error": None},
        {"mode_requested": "pipeline", "passed": True, "first_plan_error_codes": ["AMBIGUOUS_TARGET"],
         "final_error_codes": [], "api_calls": 3, "seconds": 5.0, "error": None},
        {"mode_requested": "pipeline", "passed": True, "first_plan_error_codes": [],
         "final_error_codes": [], "api_calls": 2, "seconds": 4.0, "error": None},
    ]
    table = summarise(rows)
    assert table["baseline"]["pass_rate"] == 0.0
    assert table["pipeline"] == {**table["pipeline"], "runs": 2, "passed": 2, "pass_rate": 1.0,
                                 "first_draft_with_errors": 1, "avg_api_calls": 2.5}


# ---- 遠端示範模式 -----------------------------------------------------------
def scene_without_jack_photo():
    scene = json.loads(json.dumps(SCENE))
    for photo in scene["photos"]:
        photo["shows"] = [o for o in photo["shows"] if o != "obj_14"]
    return scene


def test_remote_candidates_only_use_visible_objects():
    scene = scene_without_jack_photo()
    assert "obj_14" in {c["object_id"] for c in build_candidates(scene)}
    assert "obj_14" not in {c["object_id"] for c in build_candidates(scene, remote=True)}


def test_remote_generation_rejects_invisible_answer():
    scene = scene_without_jack_photo()
    bad = plan_with(3, object_id="obj_14", constraints={"region": "黑板下方"},
                    answer_field="attributes.labels", transform="last_digit")
    result = generate(scene, ScriptedLLM(bad, GOOD_PLAN, GOOD_TEXT), remote=True)
    assert "REMOTE_NOT_VISIBLE" in result.first_plan_codes and result.passed
    assert result.game["generated_by"]["remote_ready"] is True


# ---- 2026-12-14 Colab 實測後的修正 -------------------------------------------
from roomquest.planner import call_with_retry
from roomquest.verifier import verify


class FakeAPIError(Exception):
    pass


def test_rate_limit_waits_then_succeeds():
    waits, calls = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise FakeAPIError("Error code: 429 - Rate limit reached for model on tokens per minute. "
                               "Please try again in 2.5s. key=gsk_SECRET123")
        return "ok"
    log = []
    assert call_with_retry(flaky, sleep=waits.append, log=log) == "ok"
    assert waits == [3.5, 3.5] and len(log) == 2
    assert "gsk_SECRET123" not in json.dumps(log)


def test_non_retryable_error_explains_reason_without_key():
    def bad():
        raise FakeAPIError("Error code: 401 - Invalid API Key gsk_SECRET123")
    with pytest.raises(PlannerError) as info:
        call_with_retry(bad, sleep=lambda s: None)
    message = str(info.value)
    assert "401" in message and "gsk_SECRET123" not in message and "API key" in message


def test_rate_limit_gives_up_with_clear_message():
    def always_limited():
        raise FakeAPIError("429 Too Many Requests")
    with pytest.raises(PlannerError, match="限流"):
        call_with_retry(always_limited, max_retries=2, sleep=lambda s: None)


def test_writer_gets_chinese_meaning_not_english_field_name():
    """實測時模型把 attributes.extension 翻成「副檔名」；現在寫作階段只看到中文說明。"""
    llm = ScriptedLLM(GOOD_PLAN, GOOD_TEXT)
    generate(SCENE, llm, seed=1)
    writer_prompt = llm.calls[1]["user"]
    assert "公告最後括號裡的分機號碼" in writer_prompt
    assert "attributes.extension" not in writer_prompt and "extension" not in writer_prompt


def test_jargon_in_hints_is_rejected():
    """實測 baseline 的提示寫了「檢視它的屬性欄位，找 vertical_vents」。"""
    scene, game = load_json(B0203_DIR / "scene.json"), load_json(B0203_DIR / "game.json")
    game["levels"][1]["hints"][1] = "檢視它的屬性欄位，找 vertical_vents。"
    issue = next(i for i in verify(scene, game).errors if i.code == "JARGON_IN_TEXT")
    assert issue.step == 2 and "vertical_vents" in issue.detail["words"]


def test_writer_jargon_triggers_rewrite():
    jargon = json.loads(json.dumps(GOOD_TEXT))
    jargon["levels"][0]["hints"][2] = "答案就是 extension 欄位的最後一位。"
    result = generate(SCENE, ScriptedLLM(GOOD_PLAN, jargon, {"levels": [GOOD_TEXT["levels"][0]]}))
    assert result.passed and result.write_revisions == 1


def test_seed_is_recorded_and_reproducible():
    a, b = ScriptedLLM(GOOD_PLAN, GOOD_TEXT), ScriptedLLM(GOOD_PLAN, GOOD_TEXT)
    r1, r2 = generate(SCENE, a, seed=7), generate(SCENE, b, seed=7)
    assert r1.game["generated_by"]["seed"] == 7
    assert a.calls[0]["user"] == b.calls[0]["user"]


def test_crashed_runs_do_not_count_as_failures():
    rows = [
        {"mode_requested": "pipeline", "passed": True, "first_plan_error_codes": [], "final_error_codes": [],
         "api_calls": 2, "seconds": 6.0, "error": None},
        {"mode_requested": "pipeline", "passed": False, "first_plan_error_codes": [], "final_error_codes": [],
         "api_calls": 1, "seconds": 0.0, "error": "模型呼叫失敗（限流）"},
    ]
    row = summarise(rows)["pipeline"]
    assert row["completed"] == 1 and row["crashed"] == 1 and row["pass_rate"] == 1.0 and row["avg_api_calls"] == 2


# ---- 謎語風格 -----------------------------------------------------------------
def test_riddle_style_changes_only_the_writer_prompt():
    from roomquest.planner import RIDDLE_RULES, SYSTEM_PLAN

    llm = ScriptedLLM(GOOD_PLAN, GOOD_TEXT)
    result = generate(SCENE, llm, style="riddle", seed=1)
    assert result.passed, result.report.to_text()
    assert llm.calls[0]["system"] == SYSTEM_PLAN                       # 規劃不變
    assert RIDDLE_RULES in llm.calls[1]["system"]                      # 寫作加上謎語規則
    brief = json.loads(llm.calls[1]["user"].split("關卡計畫：\n", 1)[1])
    assert brief[0]["appearance"]["color"] == "粉紅色"                  # 給模型編謎面的外觀素材
    assert result.game["generated_by"]["style"] == "riddle"
    assert result.game["levels"][0]["answer"] == "6"                    # 答案仍由程式計算


def test_plain_style_is_default_and_unknown_style_is_rejected():
    from roomquest.planner import RIDDLE_RULES

    llm = ScriptedLLM(GOOD_PLAN, GOOD_TEXT)
    result = generate(SCENE, llm, seed=1)
    assert RIDDLE_RULES not in llm.calls[1]["system"] and "appearance" not in llm.calls[1]["user"]
    assert result.game["generated_by"]["style"] == "plain"
    with pytest.raises(ValueError):
        generate(SCENE, ScriptedLLM(), style="pun")


def test_count_answers_have_a_chinese_label():
    from roomquest.planner import answer_label

    assert "數數看" in answer_label({"count": 3}, "count")
    assert answer_label({"answer_labels": {"count": "吊燈的數量"}}, "count") == "吊燈的數量"


# ---- 主持人退回修改 -------------------------------------------------------------
def _base_game():
    return generate(SCENE, ScriptedLLM(GOOD_PLAN, GOOD_TEXT), seed=1).game


def test_host_feedback_rewrites_only_the_commented_level():
    from roomquest.planner import revise_game

    game = _base_game()
    new_text = {"levels": [{"step": 2, "clue": "窗邊角落高處的白色箱子，數一數側面直的通風孔。",
                            "hints": ["往窗邊看", "窗簾上方", "上下兩排加起來"]}]}
    llm = ScriptedLLM(new_text)
    result = revise_game(SCENE, game, llm, {2: "提示太難，請說明在窗簾上方"}, what="write")
    assert result.passed, result.report.to_text()
    assert len(llm.calls) == 1 and "提示太難" in llm.calls[0]["user"]
    levels = result.game["levels"]
    assert levels[0]["clue"] == game["levels"][0]["clue"] and levels[2]["clue"] == game["levels"][2]["clue"]
    assert levels[1]["hints"][1] == "窗簾上方" and levels[1]["answer"] == game["levels"][1]["answer"]
    meta = result.game["generated_by"]
    assert meta["revised_from"] == game["game_id"] and meta["host_feedback"] == {"2": "提示太難，請說明在窗簾上方"}
    assert result.game["approval"] == "待主持人核准"


def test_host_feedback_can_replace_a_level():
    from roomquest.planner import revise_game

    game = _base_game()
    eraser = next(c for c in build_candidates(SCENE) if c["object_id"] == "obj_03")
    source = next(s for s in eraser["answer_sources"] if s["field"] == "attributes.model" and s["transform"] == "last_digit")
    new_plan = plan_with(3, object_id="obj_03", constraints=eraser["unique_constraints"][0],
                         answer_field=source["field"], transform=source["transform"])
    new_text = {"levels": [{"step": 3, "clue": "前門旁會吸粉筆灰的機器，型號最後一個數字是什麼？",
                            "hints": ["門邊", "清板擦用的", "看型號"]}]}
    llm = ScriptedLLM(new_plan, new_text)
    result = revise_game(SCENE, game, llm, {3: "門牌太簡單，換一個物品"}, what="plan")
    assert result.passed, result.report.to_text()
    assert "門牌太簡單" in llm.calls[0]["user"]
    assert [lv["references"][0]["object_id"] for lv in result.game["levels"]] == ["obj_01", "obj_02", "obj_03"]
    assert result.game["levels"][2]["answer"] == "8"                     # 答案仍由程式計算
    assert result.game["levels"][0]["clue"] == game["levels"][0]["clue"]  # 沒意見的關卡不動


def test_host_feedback_needs_at_least_one_comment():
    from roomquest.planner import revise_game

    with pytest.raises(ValueError):
        revise_game(SCENE, _base_game(), ScriptedLLM(), {1: "  "})


def test_left_right_in_hints_triggers_one_rewrite():
    text = json.loads(json.dumps(GOOD_TEXT))
    text["levels"][0]["hints"][1] = "黑板右上角"
    fixed = {"levels": [{"step": 1, "clue": GOOD_TEXT["levels"][0]["clue"], "hints": ["在黑板上", "靠窗那一側的上方", "看分機"]}]}
    llm = ScriptedLLM(GOOD_PLAN, text, fixed)
    result = generate(SCENE, llm, seed=1)
    assert result.write_revisions == 1 and "DIRECTION_WORD" in llm.calls[2]["user"]
    assert "DIRECTION_WORD" not in [i.code for i in result.report.warnings]



# ---- 2026-12-20 遊玩後的改進 ----------------------------------------------------
def test_ai_games_get_a_focused_hint_photo(tmp_path):
    from roomquest.planner import hint_photo
    scene_dir = make_scene_copy(tmp_path)
    result = run_once(SCENE, ScriptedLLM(GOOD_PLAN, GOOD_TEXT), "pipeline")
    photos = [lv.get("hint_image") for lv in result.game["levels"]]
    assert all(p and p.startswith("../photos/") for p in photos)
    # 公告出現在 03（公告、鐵箱兩個物品）；網路孔面板只出現在 11（單一物品）
    assert hint_photo(SCENE, "obj_14").endswith("11_network_panel_below_board.jpg") or "11_" in hint_photo(SCENE, "obj_14")
    game_path, _ = save_outputs(result, scene_dir, tmp_path / "logs")
    game = load_approved_game(scene_dir / "scene.json", game_path, allow_unapproved=True)
    assert len(game["_hint_images"]) == 3


def test_writer_hints_must_be_plain_and_concrete():
    from roomquest.planner import RIDDLE_RULES, SYSTEM_WRITE
    assert "三層都用白話、不用比喻" in SYSTEM_WRITE and "日常名稱" in SYSTEM_WRITE
    assert "謎語只用在線索" in RIDDLE_RULES and "換一個角度暗示" not in RIDDLE_RULES


def test_writer_sees_how_visible_the_target_is():
    llm = ScriptedLLM(GOOD_PLAN, GOOD_TEXT)
    generate(SCENE, llm, seed=1, style="riddle")
    brief = json.loads(llm.calls[1]["user"].split("關卡計畫：\n", 1)[1])
    assert {b["target_visibility"] for b in brief} <= {"明顯", "普通", "不顯眼"}
    assert "不顯眼" in llm.calls[1]["system"]
