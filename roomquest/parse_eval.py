"""照片解析品質：把解析草稿和主持人確認過的 scene.json 比較。

    python -m roomquest.parse_eval logs/parses/<解析紀錄>.json data/scenes/classroom-b0203/scene.json

比較兩件事：
1. 物品：主持人確認的物品裡，解析器找到幾個（召回）。草稿多出來的物品不算錯，
   列出來讓主持人決定保留或刪除。
2. 答案數值：主持人確認的每個可出題數值（scene.json 的 answer_labels），解析器有沒有讀對。
   這是出題真正用到的部分，讀錯就會出錯題。

物品配對是程式用「讀到的數值、名稱用字、類別」自動比對的，可能配錯；
可以用 --mapping 指定 {"確認物品 id": "草稿物品 id"} 修正，修正過的配對會記在結果裡。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from .verifier import get_field, load_json


def compact(value: Any) -> str:
    """比較用：全形轉半形、小寫、去掉空白與標點。「2 3」與「23」、「DF-168」與「DF168」視為相同。"""
    text = str(value).translate({c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}).lower()
    return re.sub(r"[^0-9a-z一-鿿]", "", text)


def _values(obj: dict[str, Any]) -> list[str]:
    values = [compact(v) for v in (obj.get("attributes") or {}).values() if not isinstance(v, bool)]
    if obj.get("text"):
        values.append(compact(obj["text"]))
    return [v for v in values if v]


def gold_readings(obj: dict[str, Any]) -> list[tuple[str, str, str]]:
    """主持人確認的可出題數值：(欄位, 說明, 值)。只算 attributes.*，text 與 attributes 重複的不重算。"""
    rows = []
    for path, label in (obj.get("answer_labels") or {}).items():
        if not path.startswith("attributes."):
            continue
        value = get_field(obj, path)
        if value is not None and not isinstance(value, bool):
            rows.append((path, label, str(value)))
    return rows


def reading_found(gold_value: str, parsed: dict[str, Any]) -> bool:
    """讀對：草稿某個讀數與確認值相同，或確認值完整出現在草稿抄下的文字裡（前後不能緊接數字或英文）。"""
    target = compact(gold_value)
    if not target:
        return False
    if any(compact(v) == target for v in (parsed.get("attributes") or {}).values() if not isinstance(v, bool)):
        return True
    # 文字先依空白與標點切開再比對（「Point DF-168」裡有 Point），也接受整段去掉空白後前後不接英數字的情況
    raw_text = str(parsed.get("text") or "")
    if any(compact(token) == target for token in re.split(r"[\s,，。、:：;；()（）/／]+", raw_text)):
        return True
    text = compact(raw_text)
    return re.search(rf"(?<![0-9a-z]){re.escape(target)}(?![0-9a-z])", text) is not None


def _match_score(gold: dict[str, Any], parsed: dict[str, Any]) -> float:
    score = 0.0
    score += 3 * sum(reading_found(v, parsed) for _, _, v in gold_readings(gold))
    g, p = set(compact(gold["name"])), set(compact(parsed["name"]))
    if g and p:
        score += len(g & p) / len(g | p) * 2
    if compact(gold.get("category", "")) and compact(gold.get("category", "")) == compact(parsed.get("category", "")):
        score += 1
    return score


def match_objects(gold: list[dict], parsed: list[dict], mapping: dict[str, str] | None = None,
                  threshold: float = 0.8) -> dict[str, str | None]:
    """貪婪配對：分數高的先配，每個草稿物品只用一次。mapping 指定的配對優先。"""
    mapping = dict(mapping or {})
    result: dict[str, str | None] = {g["id"]: mapping.get(g["id"]) for g in gold}
    used = {v for v in result.values() if v}
    pairs = sorted(((_match_score(g, p), g["id"], p["id"]) for g in gold for p in parsed
                    if result[g["id"]] is None), reverse=True)
    for score, gid, pid in pairs:
        if score < threshold or result[gid] is not None or pid in used:
            continue
        result[gid] = pid
        used.add(pid)
    return result


def evaluate(draft: dict[str, Any], gold_scene: dict[str, Any], mapping: dict[str, str] | None = None) -> dict[str, Any]:
    gold = [o for o in gold_scene["objects"] if o.get("confirmed")]
    parsed = draft["objects"]
    by_id = {p["id"]: p for p in parsed}
    pairs = match_objects(gold, parsed, mapping)
    object_rows, reading_rows = [], []
    for g in gold:
        pid = pairs[g["id"]]
        p = by_id.get(pid) if pid else None
        object_rows.append({"gold_id": g["id"], "gold_name": g["name"], "parsed_id": pid,
                            "parsed_name": p["name"] if p else None,
                            "matched_by": "mapping" if mapping and g["id"] in mapping else ("auto" if p else None)})
        for path, label, value in gold_readings(g):
            if p is None:
                status, seen = "沒找到物品", None
            else:
                status = "讀對" if reading_found(value, p) else "讀錯或沒讀到"
                seen = {k: v for k, v in (p.get("attributes") or {}).items()}
            reading_rows.append({"gold_id": g["id"], "name": g["name"], "field": path, "label": label,
                                 "confirmed": value, "status": status, "parsed_readings": seen})
    matched = {r["parsed_id"] for r in object_rows if r["parsed_id"]}
    extra = [{"id": p["id"], "name": p["name"], "region": p["region"]} for p in parsed if p["id"] not in matched]
    n_read = len(reading_rows)
    correct = sum(r["status"] == "讀對" for r in reading_rows)
    return {
        "summary": {
            "gold_objects": len(gold), "found_objects": len(matched),
            "object_recall": round(len(matched) / len(gold), 2) if gold else None,
            "draft_objects": len(parsed), "extra_objects": len(extra),
            "gold_readings": n_read, "readings_correct": correct,
            "reading_accuracy": round(correct / n_read, 2) if n_read else None,
            "draft_unsure_items": sum(1 for p in parsed if p.get("unsure")),
        },
        "objects": object_rows, "readings": reading_rows, "extra": extra,
        "mapping_used": mapping or {},
    }


def to_markdown(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines = [
        "| 項目 | 結果 |", "|---|---|",
        f"| 找到主持人確認的物品 | {s['found_objects']} / {s['gold_objects']} |",
        f"| 可出題數值讀對 | {s['readings_correct']} / {s['gold_readings']} |",
        f"| 草稿物品總數（含多出來的） | {s['draft_objects']}（多 {s['extra_objects']} 個） |",
        f"| 草稿自己標「需現場確認」的物品 | {s['draft_unsure_items']} |",
        "", "| 物品 | 數值說明 | 主持人確認 | 解析結果 | 草稿讀到的值 |", "|---|---|---|---|---|",
    ]
    for r in result["readings"]:
        seen = "、".join(f"{k}={v}" for k, v in (r["parsed_readings"] or {}).items()) or "—"
        lines.append(f"| {r['name']} | {r['label']} | {r['confirmed']} | {r['status']} | {seen} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="比較照片解析草稿與主持人確認的場景")
    parser.add_argument("parse_log", help="logs/parses/ 裡的解析紀錄，或 scene 草稿 JSON")
    parser.add_argument("gold_scene", help="主持人確認過的 scene.json")
    parser.add_argument("--mapping", default=None, help='JSON 檔：{"確認物品 id": "草稿物品 id"}')
    parser.add_argument("--out", default=None, help="結果另存成 JSON")
    args = parser.parse_args(argv)
    data = load_json(args.parse_log)
    draft = data.get("scene_draft", data)
    mapping = load_json(args.mapping) if args.mapping else None
    result = evaluate(draft, load_json(args.gold_scene), mapping)
    print(to_markdown(result))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
