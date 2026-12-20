"""主持人端的資料處理（不含介面）：解析草稿 ⇄ 可編輯表格、儲存場景、記錄主持人修改了什麼。

主持人修改紀錄（logs/parses/<scene>-edits-*.json）是報告「解析品質」的第二份數據：
新增、刪除、修改了幾個物品與欄位，代表照片解析離「可以直接用」還差多少。
"""

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import Any

from .parser import _clean_value, prepare_photo
from .verifier import VISIBILITY, Report, check_scene

# 主持人最常看、最常改的欄位放前面：確認與否、名稱位置、讀數、待確認事項
COLUMNS = ["id", "已確認", "名稱", "位置", "顯眼程度", "可讀數值", "數值說明", "待確認事項", "顏色", "類別", "用途",
           "數量", "照片文字", "會被移動", "內容會變", "出現在照片", "併入"]
DATATYPES = ["str", "bool", "str", "str", "str", "str", "str", "str", "str", "str", "str",
             "number", "str", "bool", "bool", "str", "str"]
SPLIT = re.compile(r"[；;\n]+")
LIST_SPLIT = re.compile(r"[、，,]+")


# ---- 場景 ⇄ 表格 -------------------------------------------------------------
def _pairs_to_text(pairs: dict[str, Any]) -> str:
    return "；".join(f"{k}={v}" for k, v in pairs.items())


def scene_to_rows(scene: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for obj in scene["objects"]:
        labels = {k.removeprefix("attributes."): v for k, v in (obj.get("answer_labels") or {}).items()
                  if k.startswith("attributes.")}
        cells = {
            "id": obj["id"], "已確認": bool(obj.get("confirmed")), "名稱": obj["name"],
            "位置": obj.get("region", ""), "顯眼程度": obj.get("visibility", ""), "可讀數值": _pairs_to_text(obj.get("attributes") or {}),
            "數值說明": _pairs_to_text(labels), "待確認事項": "；".join(obj.get("unsure", [])),
            "顏色": obj.get("color", ""), "類別": obj.get("category", ""), "用途": "、".join(obj.get("use", [])),
            "數量": obj.get("count", 1), "照片文字": obj.get("text") or "",
            "會被移動": bool(obj.get("movable")), "內容會變": bool(obj.get("dynamic")),
            "出現在照片": "、".join(obj.get("seen_in", [])), "併入": "",
        }
        rows.append([cells[c] for c in COLUMNS])
    return rows


def _parse_pairs(text: Any, what: str, name: str, errors: list[str]) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for part in SPLIT.split(str(text or "")):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            errors.append(f"「{name}」的{what}「{part}」少了 =，格式是 key=值，例如 extension=5036。")
            continue
        key, value = (s.strip() for s in part.split("=", 1))
        if not re.fullmatch(r"[a-z][a-z0-9_]*", key):
            errors.append(f"「{name}」的{what} key「{key}」只能用小寫英文、數字與底線，例如 room、vertical_vents。")
            continue
        if value:
            pairs[key] = value
    return pairs


def _table_value(text: str) -> Any:
    lowered = text.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    return _clean_value(text)


def _cell(row: list[Any], column: str) -> Any:
    value = row[COLUMNS.index(column)] if len(row) > COLUMNS.index(column) else None
    if value is None or (isinstance(value, float) and value != value):  # NaN
        return None
    return value


def rows_to_scene(rows: list[list[Any]], base: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """把主持人編輯過的表格轉回 scene。名稱或位置空白的列報錯，不替主持人補。"""
    errors: list[str] = []
    base_objects = {o["id"]: o for o in base.get("objects", [])}
    # 新物品不重用草稿裡的 id（包括被刪掉的），修改紀錄才不會把「刪掉再新增」算成「修改」
    used_ids = {str(_cell(r, "id")).strip() for r in rows if _cell(r, "id")} | set(base_objects)
    next_index = 1
    objects = []
    merges: dict[str, str] = {}
    for line, row in enumerate(rows, start=1):
        if not any(str(_cell(row, c) or "").strip() for c in ("id", "名稱", "位置", "可讀數值", "數值說明", "照片文字")):
            continue  # 空白列（或被清空、等於刪除的列）
        name = str(_cell(row, "名稱") or "").strip()
        region = str(_cell(row, "位置") or "").strip()
        if not name or not region:
            errors.append(f"第 {line} 列缺少{'名稱' if not name else '位置'}；每個物品都要有名稱和位置。")
            continue
        obj_id = str(_cell(row, "id") or "").strip()
        if not obj_id:
            while f"obj_{next_index:02d}" in used_ids:
                next_index += 1
            obj_id = f"obj_{next_index:02d}"
            used_ids.add(obj_id)
        old = base_objects.get(obj_id, {})
        old_attributes = old.get("attributes") or {}
        attributes = {}
        for k, v in _parse_pairs(_cell(row, "可讀數值"), "可讀數值", name, errors).items():
            # 值沒被改過就保留原本的型別（表格裡一律是文字，"23" 與 23 看不出差別）
            attributes[k] = old_attributes[k] if k in old_attributes and str(old_attributes[k]) == v else _table_value(v)
        labels = _parse_pairs(_cell(row, "數值說明"), "數值說明", name, errors)
        if "count" in attributes:
            errors.append(f"「{name}」的可讀數值裡有 count；數量請只填在「數量」欄，兩邊都填容易不一致。")
        for key, value in attributes.items():
            if key not in labels and not isinstance(value, bool):  # 是非值不會拿來當答案
                errors.append(f"「{name}」的數值 {key} 沒有說明；AI 出題時只看得到說明，請在「數值說明」寫 {key}=要讀物品上的哪裡。")
        count = _cell(row, "數量")
        try:
            count = int(count) if count not in (None, "") else 1
        except (TypeError, ValueError):
            errors.append(f"「{name}」的數量「{count}」不是整數。")
            count = 1
        obj: dict[str, Any] = {
            "id": obj_id, "name": name,
            "category": str(_cell(row, "類別") or "").strip() or name,
            "use": [u.strip() for u in LIST_SPLIT.split(str(_cell(row, "用途") or "")) if u.strip()],
            "color": str(_cell(row, "顏色") or "").strip(),
            "region": region, "count": count,
        }
        text = str(_cell(row, "照片文字") or "").strip()
        if text:
            obj["text"] = text
        obj["attributes"] = attributes
        answer_labels = {f"attributes.{k}": v for k, v in labels.items() if k in attributes}
        if text:  # 表格只編輯 attributes 的說明；照片文字（text）的說明沿用原本的
            answer_labels.update({k: v for k, v in (old.get("answer_labels") or {}).items() if k == "text"})
        if answer_labels:
            obj["answer_labels"] = answer_labels
        obj["relations"] = copy.deepcopy(old.get("relations", []))
        obj.update({
            "touchable": bool(old.get("touchable", False)),
            "movable": bool(_cell(row, "會被移動")), "dynamic": bool(_cell(row, "內容會變")),
            "confirmed": bool(_cell(row, "已確認")),
            "seen_in": [s.strip() for s in LIST_SPLIT.split(str(_cell(row, "出現在照片") or "")) if s.strip()],
        })
        visibility = str(_cell(row, "顯眼程度") or "").strip()
        if visibility:
            if visibility in VISIBILITY:
                obj["visibility"] = visibility
            else:
                errors.append(f"「{name}」的顯眼程度「{visibility}」只能填 {'、'.join(VISIBILITY)}（或留空）。")
        unsure = [u.strip() for u in SPLIT.split(str(_cell(row, "待確認事項") or "")) if u.strip()]
        if unsure:
            obj["unsure"] = unsure
        target = str(_cell(row, "併入") or "").strip()
        if target:
            merges[obj_id] = target
        objects.append(obj)

    ids = [o["id"] for o in objects]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        errors.append(f"物品 id {dup} 重複。")
    objects = _apply_merges(objects, merges, errors)
    ids = [o["id"] for o in objects]
    kept = set(ids)
    for obj in objects:  # 刪掉的物品，指向它的關係也一起拿掉
        obj["relations"] = [r for r in obj["relations"] if r.get("object") in kept]

    scene = copy.deepcopy({k: v for k, v in base.items() if k != "objects"})
    scene["objects"] = objects
    for photo in scene.get("photos", []):
        name = Path(photo["file"]).name
        photo["shows"] = [o["id"] for o in objects if name in o.get("seen_in", []) and o["attributes"]]
    return scene, errors


def _apply_merges(objects: list[dict[str, Any]], merges: dict[str, str], errors: list[str]) -> list[dict[str, Any]]:
    """主持人在「併入」欄填了目標 id：把這列併進目標（合併出現的照片與目標沒有的讀數），再刪掉這列。"""
    by_id = {o["id"]: o for o in objects}
    for source, target in merges.items():
        if target not in by_id or target == source:
            errors.append(f"{source} 的「併入」寫了 {target}，但找不到這個物品 id。")
            continue
        if target in merges:
            errors.append(f"{source} 要併入 {target}，但 {target} 自己也要併入別的物品；請直接併到最後保留的那一個。")
            continue
        src, dst = by_id[source], by_id[target]
        dst["seen_in"] += [f for f in src.get("seen_in", []) if f not in dst["seen_in"]]
        for key, value in src.get("attributes", {}).items():
            if key not in dst["attributes"]:
                dst["attributes"][key] = value
                label = (src.get("answer_labels") or {}).get(f"attributes.{key}")
                if label:
                    dst.setdefault("answer_labels", {})[f"attributes.{key}"] = label
            elif str(dst["attributes"][key]) != str(value):
                errors.append(f"{source} 併入 {target} 時，{key} 的值不同（{value} / {dst['attributes'][key]}）；"
                              f"請先把兩列改成一樣，或刪掉其中一個。")
    gone = {s for s, t in merges.items() if t in by_id and t != s and t not in merges}
    for obj in objects:
        obj["relations"] = [dict(r, object=merges.get(r.get("object"), r.get("object"))) if r.get("object") in gone else r
                            for r in obj.get("relations", [])]
    return [o for o in objects if o["id"] not in gone]


# ---- 主持人修改紀錄 -----------------------------------------------------------
TRACKED_FIELDS = ["name", "category", "use", "color", "region", "visibility", "count", "text", "attributes",
                  "answer_labels", "movable", "dynamic", "seen_in"]


def edit_summary(draft: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
    """草稿到最後版本，主持人改了什麼。物品用 id 對應。"""
    before = {o["id"]: o for o in draft["objects"]}
    after = {o["id"]: o for o in final["objects"]}
    added = [i for i in after if i not in before]
    deleted = [i for i in before if i not in after]
    modified: dict[str, list[str]] = {}
    value_changes = []
    for obj_id in after.keys() & before.keys():
        changed = [f for f in TRACKED_FIELDS if (before[obj_id].get(f) or None) != (after[obj_id].get(f) or None)]
        if changed:
            modified[obj_id] = changed
        old_attr, new_attr = before[obj_id].get("attributes") or {}, after[obj_id].get("attributes") or {}
        for key in old_attr.keys() | new_attr.keys():
            if str(old_attr.get(key)) != str(new_attr.get(key)):
                value_changes.append({"object_id": obj_id, "name": after[obj_id]["name"], "key": key,
                                      "draft": old_attr.get(key), "host": new_attr.get(key)})
    return {
        "draft_objects": len(before), "final_objects": len(after),
        "added": added, "deleted": deleted, "modified": modified,
        "fields_modified": sum(len(v) for v in modified.values()),
        "value_changes": sorted(value_changes, key=lambda c: (c["object_id"], c["key"])),
        "confirmed": sum(1 for o in final["objects"] if o.get("confirmed")),
    }


# ---- 儲存 -------------------------------------------------------------------
class SceneExists(Exception):
    pass


def save_scene(scene: dict[str, Any], photo_paths: list[str | Path], scenes_root: str | Path,
               draft: dict[str, Any] | None = None, log_dir: str | Path | None = None) -> tuple[Path, Report, Path | None]:
    """寫入 data/scenes/<scene_id>/：照片（轉正、去 EXIF）與 scene.json。
    不會覆蓋手工建立的場景（例如 B0203）：已存在的 scene.json 沒有 parsed_by 就拒絕。"""
    scene_dir = Path(scenes_root) / scene["scene_id"]
    target = scene_dir / "scene.json"
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if "parsed_by" not in existing:
            raise SceneExists(f"{target} 是手工建立的場景，不能被照片解析結果覆蓋；請換一個場景 id。")
    for path in photo_paths:
        path = Path(path)
        dst = scene_dir / "photos" / path.name  # 主持人頁收照片時已統一轉成 .jpg
        if path.resolve() != dst.resolve():
            prepare_photo(path, dst)
    report = Report()
    check_scene(scene, report)
    scene_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(scene, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    edits_path = None
    if draft is not None and log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        edits_path = log_dir / f"{scene['scene_id']}-edits-{time.strftime('%Y%m%d-%H%M%S')}.json"
        edits_path.write_text(json.dumps({"scene_id": scene["scene_id"], "summary": edit_summary(draft, scene),
                                          "draft": draft, "final": scene}, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    return target, report, edits_path


# ---- 主持人審題 ---------------------------------------------------------------
# 「主持人意見」放在第 2 欄：表格很寬時也看得到，不用往右捲
LEVEL_COLUMNS = ["關", "主持人意見", "線索", "提示 1", "提示 2", "提示 3", "答案", "物品"]
_L = {name: i for i, name in enumerate(LEVEL_COLUMNS)}


def _lv(row: list[Any], name: str) -> Any:
    i = _L[name]
    value = row[i] if len(row) > i else None
    if value is None or (isinstance(value, float) and value != value) or str(value).strip().lower() == "nan":
        return ""
    return value


def game_to_rows(game: dict[str, Any], scene: dict[str, Any]) -> list[list[Any]]:
    names = {o["id"]: o["name"] for o in scene.get("objects", [])}
    rows = []
    for lv in game.get("levels", []):
        hints = list(lv.get("hints", [])) + ["", "", ""]
        obj_id = (lv.get("references") or [{}])[0].get("object_id", "")
        cells = {"關": lv["step"], "主持人意見": "", "線索": lv["clue"], "提示 1": hints[0], "提示 2": hints[1],
                 "提示 3": hints[2], "答案": lv["answer"], "物品": f"{names.get(obj_id, '?')}（{obj_id}）"}
        rows.append([cells[c] for c in LEVEL_COLUMNS])
    return rows


def apply_text_edits(game: dict[str, Any], rows: list[list[Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """把主持人在表格裡直接改的線索、提示寫回遊戲。答案與物品不能在這裡改（要改請用「換題」）。"""
    edited = copy.deepcopy(game)
    changes = []
    by_step = {int(float(r[0])): r for r in rows if r and str(r[0]).strip().replace(".0", "").isdigit()}
    for lv in edited["levels"]:
        row = by_step.get(lv["step"])
        if row is None:
            continue
        clue = str(_lv(row, "線索")).strip()
        hints = [str(_lv(row, f"提示 {k}")).strip() for k in (1, 2, 3)]
        hints = [h for h in hints if h]
        if clue and clue != lv["clue"]:
            changes.append({"step": lv["step"], "field": "clue", "before": lv["clue"], "after": clue})
            lv["clue"] = clue
        if hints and hints != lv["hints"]:
            changes.append({"step": lv["step"], "field": "hints", "before": lv["hints"], "after": hints})
            lv["hints"] = hints
    if changes:
        edited.setdefault("generated_by", {})["host_text_edits"] = \
            edited.get("generated_by", {}).get("host_text_edits", 0) + len(changes)
    return edited, changes


def feedback_from_rows(rows: list[list[Any]]) -> dict[int, str]:
    return {int(float(r[0])): str(_lv(r, "主持人意見")).strip() for r in rows
            if r and str(r[0]).strip().replace(".0", "").isdigit() and str(_lv(r, "主持人意見")).strip()}


def log_review(log_dir: str | Path, scene_id: str, event: dict[str, Any]) -> Path:
    """主持人每一次審題動作（直接改字、依意見重寫、換題、不核准、核准）都記一行，是報告的數據。"""
    path = Path(log_dir) / f"{scene_id}-reviews.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **event}, ensure_ascii=False) + "\n")
    return path
