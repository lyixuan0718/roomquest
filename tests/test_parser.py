"""照片解析、解析評估與主持人表格的測試。用假模型，不呼叫真的 API。"""

import base64
import io
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from roomquest.host import SceneExists, edit_summary, rows_to_scene, save_scene, scene_to_rows, COLUMNS
from roomquest.parse_eval import compact, evaluate, reading_found
from roomquest.parser import MAX_IMAGES_PER_CALL, encode_image, parse_photos, prepare_photo
from roomquest.planner import build_candidates
from roomquest.verifier import Report, check_scene, load_json

ROOT = Path(__file__).resolve().parents[1]
B0203 = ROOT / "data" / "scenes" / "classroom-b0203"
GOLD = load_json(B0203 / "scene.json")
PHOTOS = [B0203 / p["file"] for p in GOLD["photos"]]


class FakeVision:
    """依序回傳寫好的回覆，並記錄每次收到幾張圖。"""

    model = "fake-vision"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, system, user, images, temperature):
        self.calls.append({"user": user, "images": [name for name, _ in images]})
        reply = self.replies.pop(0) if self.replies else {"objects": []}
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


NOTICE = {"name": "粉紅色公告", "category": "公告", "color": "粉紅色", "region": "黑板右上角", "use": ["提醒擦桌椅"],
          "text": "……（分機：5006）", "readings": [{"key": "extension", "value": "5006", "label": "公告最後括號裡的分機號碼"}],
          "relations": [{"type": "on", "object_name": "黑板"}], "seen_in": ["03_board_right_corner.jpg"]}
BOARD = {"name": "黑板", "category": "黑板", "color": "綠色", "region": "前方牆面", "dynamic": True,
         "seen_in": ["01_front_wall.jpg", "03_board_right_corner.jpg"]}
BOX = {"name": "白色鐵箱", "category": "鐵箱", "color": "白色", "region": "窗邊角落",
       "readings": [{"key": "vertical_vents", "value": 14, "label": "側面直的通風孔總數"}],
       "unsure": "通風孔數量需現場確認", "seen_in": ["02_window_wall.jpg", "03_board_right_corner.jpg"]}


CAPTIONS = {Path(p["file"]).name: p["caption"] for p in GOLD["photos"]}


def run_fake(*replies, photos=PHOTOS):
    llm = FakeVision(*replies)
    return parse_photos(photos, llm, "b0203-parsed", "B0203 解析", CAPTIONS, "黑板牆", sleep=lambda s: None), llm


# ---- 解析 -------------------------------------------------------------------
def test_photos_are_sent_three_at_a_time_with_captions():
    result, llm = run_fake({"objects": [BOARD, NOTICE]})
    assert len(llm.calls) == 4
    assert all(len(c["images"]) <= MAX_IMAGES_PER_CALL for c in llm.calls)
    assert "黑板右側與窗邊角落" in llm.calls[0]["user"]          # 主持人寫的照片說明有送進去
    assert len(result.trace) == 4 and "data:image" not in json.dumps(result.trace)  # 紀錄不存圖片內容


def test_draft_objects_are_never_confirmed_and_cannot_be_used_for_puzzles():
    result, _ = run_fake({"objects": [BOARD, NOTICE, BOX]})
    scene = result.scene
    assert [o["id"] for o in scene["objects"]] == ["obj_01", "obj_02", "obj_03"]
    assert not any(o["confirmed"] for o in scene["objects"])
    assert build_candidates(scene) == []
    report = Report()
    check_scene(scene, report)
    assert report.passed, report.to_text()
    notice = scene["objects"][1]
    assert notice["relations"] == [{"type": "on", "object": "obj_01"}]   # 名稱換成 id
    assert notice["answer_labels"] == {"attributes.extension": "公告最後括號裡的分機號碼"}
    assert scene["objects"][2]["attributes"] == {"vertical_vents": 14}


def test_shows_only_lists_objects_with_readings():
    result, _ = run_fake({"objects": [BOARD, NOTICE]})
    photo03 = next(p for p in result.scene["photos"] if p["file"].endswith("03_board_right_corner.jpg"))
    assert photo03["shows"] == ["obj_02"]   # 黑板沒有可讀數值，不算「看得到答案」


def test_same_object_in_two_batches_is_merged_and_conflicts_go_to_host():
    other = dict(BOX, readings=[{"key": "vertical_vents", "value": 16, "label": "側面直的通風孔總數"}],
                 seen_in=["04_front_door.jpg"], unsure="")
    result, _ = run_fake({"objects": [BOX]}, {"objects": [other]})
    boxes = [o for o in result.scene["objects"] if o["name"] == "白色鐵箱"]
    assert len(boxes) == 1
    box = boxes[0]
    assert box["attributes"]["vertical_vents"] == 14              # 不替模型選，保留第一個值
    assert any("14 / 16" in u for u in box["unsure"])               # 兩個值都告訴主持人
    assert "04_front_door.jpg" in box["seen_in"]


def test_incomplete_objects_and_failed_batches_are_reported_not_filled():
    missing_region = {"name": "投影機", "readings": [{"key": "brand", "value": "EPSON", "label": "品牌字"}]}
    result, _ = run_fake({"objects": [missing_region, {"region": "講桌上"}, NOTICE]}, "抱歉，我看不清楚", photos=PHOTOS[:4])
    names = [o["name"] for o in result.scene["objects"]]
    assert names == ["粉紅色公告"]
    text = "\n".join(result.issues)
    assert "缺少位置" in text and "缺少名稱" in text and "解析失敗" in text
    assert "黑板" in text   # on → 黑板 找不到物品，關係被略過並說明


def test_unreadable_characters_are_flagged():
    blurry = dict(NOTICE, readings=[{"key": "extension", "value": "50?6", "label": "分機"}])
    result, _ = run_fake({"objects": [blurry]})
    assert any("看不清楚" in u for u in result.scene["objects"][0]["unsure"])


def test_thinking_text_is_ignored():
    reply = '<think>先找 {"objects": [] } 之類的</think>\n' + json.dumps({"objects": [NOTICE]}, ensure_ascii=False)
    result, _ = run_fake(reply, photos=PHOTOS[:1])
    assert [o["name"] for o in result.scene["objects"]] == ["粉紅色公告"]


def test_scene_id_and_photo_names_are_checked():
    with pytest.raises(ValueError):
        parse_photos(PHOTOS[:1], FakeVision(), "B0203 教室")
    with pytest.raises(ValueError):
        parse_photos([], FakeVision(), "ok-id")


# ---- 圖片 -------------------------------------------------------------------
def _decode(url):
    return base64.b64decode(url.split(",", 1)[1])


def test_large_photos_are_shrunk_but_not_cropped():
    big = PHOTOS[2]
    data = _decode(encode_image(big, max_bytes=300_000))
    assert len(data) <= 300_000
    with Image.open(io.BytesIO(data)) as small, Image.open(big) as original:
        assert abs(small.width / small.height - original.width / original.height) < 0.01


def test_rotated_phone_photo_is_turned_upright_and_exif_removed(tmp_path):
    src = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6                       # 手機直拍：需要轉 90 度
    exif[0x010F] = "PhoneMaker"
    Image.new("RGB", (40, 20), "red").save(src, exif=exif)
    with Image.open(io.BytesIO(_decode(encode_image(src)))) as sent:
        assert sent.size == (20, 40)
    dst = prepare_photo(src, tmp_path / "out" / "phone.jpg")
    with Image.open(dst) as saved:
        assert saved.size == (20, 40) and len(saved.getexif()) == 0


# ---- 評估 -------------------------------------------------------------------
def test_compact_and_reading_match():
    assert compact("2 3") == compact("23") and compact("DF-168") == compact("df168")
    assert reading_found("5036", {"attributes": {"extension": "5036"}})
    assert reading_found("5036", {"attributes": {}, "text": "請洽總務處（分機：5036）"})
    assert not reading_found("5036", {"attributes": {"x": "50361"}, "text": "電話 50361"})


def test_evaluate_counts_found_objects_and_wrong_readings():
    result, _ = run_fake({"objects": [BOARD, NOTICE, BOX]})
    ev = evaluate(result.scene, GOLD)
    s = ev["summary"]
    assert s["gold_objects"] == sum(1 for o in GOLD["objects"] if o["confirmed"])
    found = {r["gold_id"]: r["parsed_name"] for r in ev["objects"] if r["parsed_id"]}
    assert found["obj_01"] == "粉紅色公告" and found["obj_02"] == "白色鐵箱" and found["obj_11"] == "黑板"
    status = {(r["gold_id"], r["field"]): r["status"] for r in ev["readings"]}
    assert status[("obj_01", "attributes.extension")] == "讀錯或沒讀到"     # 5006 ≠ 5036
    assert status[("obj_02", "attributes.vertical_vents")] == "讀錯或沒讀到"  # 14 ≠ 16
    assert status[("obj_07", "attributes.room")] == "沒找到物品"
    assert s["readings_correct"] == 0


def test_evaluate_perfect_draft_scores_full_marks():
    ev = evaluate(GOLD, GOLD)
    assert ev["summary"]["object_recall"] == 1.0 and ev["summary"]["reading_accuracy"] == 1.0
    assert ev["summary"]["extra_objects"] == 1    # 未確認的窗戶不在比較範圍，算多出來的


# ---- 主持人表格與儲存 ---------------------------------------------------------
def test_table_round_trip_keeps_scene():
    rows = scene_to_rows(GOLD)
    assert len(rows[0]) == len(COLUMNS)
    scene, errors = rows_to_scene(rows, GOLD)
    assert errors == []
    for before, after in zip(GOLD["objects"], scene["objects"]):
        for key in ["id", "name", "color", "region", "use", "attributes", "relations", "confirmed", "dynamic"]:
            assert before.get(key) == after.get(key), (before["id"], key)
    assert build_candidates(scene) == build_candidates(GOLD)


def test_table_errors_are_reported_not_guessed():
    rows = scene_to_rows(GOLD)
    rows[0][COLUMNS.index("位置")] = ""
    rows[1][COLUMNS.index("可讀數值")] = "Vertical Vents=16"
    rows[2][COLUMNS.index("數值說明")] = ""
    _, errors = rows_to_scene(rows, GOLD)
    text = "\n".join(errors)
    assert "缺少位置" in text and "小寫英文" in text and "沒有說明" in text


def test_deleting_an_object_drops_relations_to_it_and_new_rows_get_ids():
    rows = [r for r in scene_to_rows(GOLD) if r[0] != "obj_11"]   # 刪掉黑板
    new = {"名稱": "時鐘", "類別": "時鐘", "顏色": "白色", "位置": "黑板上方", "數量": 1, "已確認": True}
    rows.append([new.get(c, False if c in ("會被移動", "內容會變") else "") for c in COLUMNS])
    scene, errors = rows_to_scene(rows, GOLD)
    assert errors == []
    assert all(r["object"] != "obj_11" for o in scene["objects"] for r in o["relations"])
    assert scene["objects"][-1]["id"] == "obj_17"   # 不重用被刪掉的 id
    summary = edit_summary(GOLD, scene)
    assert summary["added"] == ["obj_17"] and summary["deleted"] == ["obj_11"]
    assert summary["modified"] == {}


def test_edit_summary_records_value_changes():
    result, _ = run_fake({"objects": [NOTICE]}, photos=PHOTOS[:1])
    draft = result.scene
    rows = scene_to_rows(draft)
    rows[0][COLUMNS.index("可讀數值")] = "extension=5036"
    rows[0][COLUMNS.index("已確認")] = True
    final, errors = rows_to_scene(rows, draft)
    assert errors == []
    summary = edit_summary(draft, final)
    assert summary["value_changes"] == [{"object_id": "obj_01", "name": "粉紅色公告", "key": "extension",
                                         "draft": "5006", "host": "5036"}]
    assert summary["confirmed"] == 1


def test_save_scene_refuses_to_overwrite_hand_made_scene(tmp_path):
    shutil.copytree(B0203, tmp_path / "classroom-b0203")
    with pytest.raises(SceneExists):
        save_scene(GOLD, [], tmp_path)


def test_save_scene_writes_photos_without_exif_and_edit_log(tmp_path):
    src = tmp_path / "in" / "room_01.jpg"
    src.parent.mkdir()
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"
    Image.new("RGB", (30, 20), "blue").save(src, exif=exif)
    result, _ = run_fake({"objects": [NOTICE]}, photos=[src])
    path, report, edits = save_scene(result.scene, [src], tmp_path / "scenes", result.scene, tmp_path / "logs")
    assert report.passed and path.exists()
    with Image.open(path.parent / "photos" / "room_01.jpg") as saved:
        assert len(saved.getexif()) == 0
    assert json.loads(edits.read_text(encoding="utf-8"))["summary"]["draft_objects"] == 1
    save_scene(result.scene, [src], tmp_path / "scenes")   # 解析產生的場景可以重新儲存


def test_host_page_builds_and_renames_photos(tmp_path):
    from roomquest.host_ui import add_photos, build_host_app

    a = tmp_path / "a" / "IMG 001.png"
    b = tmp_path / "b" / "IMG 001.png"
    for path in (a, b):
        path.parent.mkdir()
        Image.new("RGB", (10, 10)).save(path)
    photos = add_photos([str(a), str(b)], [], str(tmp_path / "work"))
    assert [Path(p).name for p in photos] == ["IMG_001.jpg", "IMG_001_2.jpg"]   # 同名照片不會互相覆蓋
    assert build_host_app(tmp_path / "scenes", tmp_path / "logs",
                          vision_llm_factory=FakeVision, text_llm_factory=lambda: None) is not None


def test_failed_batch_is_retried_one_photo_at_a_time():
    single = {"objects": [dict(BOARD, seen_in=[])]}
    result, llm = run_fake("Request too large", single, single, single, photos=PHOTOS[:3])
    assert [len(c["images"]) for c in llm.calls] == [3, 1, 1, 1]
    assert result.trace[0]["split_into_single_photos"] is True
    assert not any("解析失敗" in i for i in result.issues)
    assert [o["name"] for o in result.scene["objects"]] == ["黑板"]


def test_count_reading_is_merged_into_count():
    lamps = {"name": "吊燈", "region": "吧台上方", "count": 1,
             "readings": [{"key": "count", "value": 3, "label": "吊燈總數"}]}
    result, _ = run_fake({"objects": [lamps]}, photos=PHOTOS[:1])
    obj = result.scene["objects"][0]
    assert obj["count"] == 3 and "count" not in obj["attributes"]


def test_host_table_rejects_count_in_readings():
    result, _ = run_fake({"objects": [NOTICE]}, photos=PHOTOS[:1])
    rows = scene_to_rows(result.scene)
    rows[0][COLUMNS.index("可讀數值")] = "extension=5036；count=2"
    rows[0][COLUMNS.index("數值說明")] = "extension=分機；count=數量"
    _, errors = rows_to_scene(rows, result.scene)
    assert any("數量請只填在「數量」欄" in e for e in errors)


def test_reading_found_in_multi_line_text():
    assert reading_found("Point", {"attributes": {}, "text": "Point\nDF-168"})
    assert not reading_found("B0203", {"attributes": {"room_number": "B2023"}, "text": "B2023 教室"})


def test_later_batches_see_objects_found_so_far_and_same_names_merge():
    second = {"objects": [dict(NOTICE, region="黑板上方", seen_in=["04_front_door.jpg"])]}
    result, llm = run_fake({"objects": [NOTICE]}, second, photos=PHOTOS[:4])
    assert "前面幾組照片已經找到" not in llm.calls[0]["user"]
    assert "粉紅色公告（黑板右上角）" in llm.calls[1]["user"]
    notices = [o for o in result.scene["objects"] if o["name"] == "粉紅色公告"]
    assert len(notices) == 1 and any("位置" in u for u in notices[0]["unsure"])


def test_similar_names_and_left_right_are_flagged_for_the_host():
    desk1 = {"name": "講桌", "category": "桌子", "region": "黑板前", "seen_in": []}
    desk2 = {"name": "講桌桌面", "category": "桌子", "region": "右側牆邊", "seen_in": []}
    result, _ = run_fake({"objects": [desk1, desk2]}, photos=PHOTOS[:1])
    a, b = result.scene["objects"]
    assert any("obj_02" in u and "併入" in u for u in a["unsure"])
    assert any("左右" in u for u in b["unsure"])


def test_host_merge_column_combines_duplicate_rows():
    from roomquest.host import COLUMNS, rows_to_scene, scene_to_rows

    lamp_a = {"name": "吊燈", "category": "燈", "region": "吧台上方", "count": 3, "seen_in": ["01_front_wall.jpg"]}
    lamp_b = {"name": "吧台吊燈", "category": "燈", "region": "吧台上方", "count": 3, "seen_in": ["02_window_wall.jpg"],
              "readings": [{"key": "brand", "value": "IKEA", "label": "燈座上的品牌"}]}
    result, _ = run_fake({"objects": [lamp_a, lamp_b]}, photos=PHOTOS[:1])
    rows = scene_to_rows(result.scene)
    rows[1][COLUMNS.index("併入")] = "obj_01"
    scene, errors = rows_to_scene(rows, result.scene)
    assert errors == []
    assert [o["id"] for o in scene["objects"]] == ["obj_01"]
    assert scene["objects"][0]["attributes"] == {"brand": "IKEA"}
    rows[1][COLUMNS.index("併入")] = "obj_09"
    assert any("找不到" in e for e in rows_to_scene(rows, result.scene)[1])


def test_host_text_edits_and_feedback_rows(tmp_path):
    from roomquest.host import apply_text_edits, feedback_from_rows, game_to_rows, log_review

    game = json.loads((ROOT / "data/scenes/classroom-b0203/game.json").read_text(encoding="utf-8"))
    rows = game_to_rows(game, GOLD)
    from roomquest.host import LEVEL_COLUMNS as C
    assert C[1] == "主持人意見"
    assert rows[0][C.index("物品")].startswith("粉紅色公告")
    rows[0][C.index("線索")] = "新的線索"
    rows[2][C.index("主持人意見")] = "提示 2 太直接"
    rows[1][C.index("主持人意見")] = float("nan")       # Gradio 空白格可能是 NaN
    edited, changes = apply_text_edits(game, rows)
    assert edited["levels"][0]["clue"] == "新的線索" and changes[0]["field"] == "clue"
    assert edited["levels"][0]["answer"] == game["levels"][0]["answer"]
    assert feedback_from_rows(rows) == {3: "提示 2 太直接"}
    path = log_review(tmp_path, "classroom-b0203", {"action": "reject", "feedback": {"3": "提示 2 太直接"}})
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["action"] == "reject"


def test_visibility_is_kept_from_parse_and_checked_in_table():
    small = dict(NOTICE, visibility="不顯眼")
    odd = dict(BOARD, visibility="超大")
    result, _ = run_fake({"objects": [small, odd]}, photos=PHOTOS[:1])
    notice, board = result.scene["objects"]
    assert notice["visibility"] == "不顯眼" and "visibility" not in board
    rows = scene_to_rows(result.scene)
    rows[1][COLUMNS.index("顯眼程度")] = "很小"
    assert any("顯眼程度" in e for e in rows_to_scene(rows, result.scene)[1])
