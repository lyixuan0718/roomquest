"""RoomQuest Verifier：用 Python 規則檢查關卡，不呼叫任何 AI。

檢查範圍只涵蓋 scene.json 中主持人已確認（confirmed=true）的物品；
照片沒拍到的東西不在檢查範圍內，這個限制必須在報告中誠實說明。

用法：
    python -m roomquest.verifier data/scenes/classroom-b305/scene.json data/scenes/classroom-b305/game.json
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .normalize import answers_match, normalize_answer

# ---- 規則常數 -------------------------------------------------------------
SAFE_ACTIONS = {"observe", "count", "read"}            # 永遠允許
TOUCH_ACTIONS = {"touch", "open"}                      # 只有全部物品 touchable 才允許
HAZARD_CATEGORIES = {"插座", "延長線", "電器", "電源", "窗戶", "滅火器"}
RELATION_KEYS = {"on", "in", "under", "next_to"}
SYMMETRIC_RELATIONS = {"next_to"}
PLAIN_KEYS = {"name", "category", "color", "region", "count", "text", "use"}
ANSWER_TYPES = {"number", "choice", "short_text"}
TRANSFORMS = {"identity", "last_digit", "digits"}
OBJECT_FIELDS = {
    "id": str, "name": str, "category": str, "use": list, "color": str, "region": str,
    "touchable": bool, "movable": bool, "dynamic": bool, "confirmed": bool,
}
LEVEL_FIELDS = {
    "step": int, "clue": str, "references": list, "actions": list,
    "answer_type": str, "answer": str, "answer_source": dict, "hints": list,
}
STEP_REF = re.compile(r"^\$step(\d+)$")
# 答案在物品上有多容易看到（主持人確認）：不顯眼的目標，線索要直接說出位置，不能只靠比喻
VISIBILITY = ("明顯", "普通", "不顯眼")
_REGION = re.compile(r"^(.+?)(右上角|左上角|右下角|左下角|上方|下方|旁邊|旁|附近|角落|溝槽|外|上|下|內|裡)?$")


_LANDMARK_SYNONYMS = {"前門": ("入口", "門口"), "窗邊": ("窗戶旁", "窗旁", "窗戶邊"), "講桌": ("講台",)}


def location_in_text(region: str, text: str) -> bool:
    """線索有沒有說出位置：地標（例如「黑板」）與方位（例如「下方」）都要出現；「黑板正下方」也算。"""
    m = _REGION.match(region.strip())
    if not m:
        return region in text
    landmark, direction = m.group(1), m.group(2)
    names = {landmark, landmark.removesuffix("牆"), *_LANDMARK_SYNONYMS.get(landmark, ())}
    if direction and ("左" in direction or "右" in direction):
        direction = None  # 線索不能用左右（DIRECTION_WORD），只要求地標
    return any(n and n in text for n in names) and (direction is None or direction in text)


# ---- 報告格式 -------------------------------------------------------------
@dataclass
class Issue:
    code: str
    severity: str  # "error" 會擋下關卡；"warning" 交給主持人判斷
    message: str
    step: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)

    def add(self, code: str, message: str, step: int | None = None,
            severity: str = "error", **detail: Any) -> None:
        self.issues.append(Issue(code, severity, message, step, detail))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def failed_steps(self) -> list[int]:
        return sorted({i.step for i in self.errors if i.step is not None})

    def codes(self) -> list[str]:
        return [i.code for i in self.issues]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "failed_steps": self.failed_steps(),
                "issues": [asdict(i) for i in self.issues]}

    def to_text(self) -> str:
        head = "通過" if self.passed else f"不通過（{len(self.errors)} 個錯誤）"
        lines = [f"驗證結果：{head}，警告 {len(self.warnings)} 個"]
        for issue in self.issues:
            where = f"第 {issue.step} 關" if issue.step else "全域"
            mark = "✗" if issue.severity == "error" else "△"
            lines.append(f"  {mark} [{issue.code}] {where}：{issue.message}")
        lines.append("  ※ 唯一性只涵蓋主持人已確認的物品，照片外的相似物品需現場確認。")
        return "\n".join(lines)

    def to_feedback(self) -> str:
        """給 Planner 的修改指示：只列錯誤，指出關卡、原因與要修正的方向。"""
        if self.passed:
            return "全部關卡通過驗證，不需要修改。"
        lines = ["以下關卡未通過 Python 驗證，請只修改這些關卡，其他關卡保持不變："]
        for issue in self.errors:
            lines.append(f"- 第 {issue.step} 關 [{issue.code}]：{issue.message}")
        return "\n".join(lines)


# ---- 工具函式 -------------------------------------------------------------
def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_field(obj: dict[str, Any], path: str) -> Any:
    value: Any = obj
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def apply_transform(value: Any, transform: str) -> str | None:
    text = str(value)
    if transform == "identity":
        return text
    digits = re.findall(r"\d", text)
    if transform == "last_digit":
        return digits[-1] if digits else None
    if transform == "digits":
        return "".join(digits) or None
    return None


def has_relation(obj: dict, rel_type: str, target_id: str, objects: dict[str, dict]) -> bool:
    if any(r.get("type") == rel_type and r.get("object") == target_id for r in obj.get("relations", [])):
        return True
    if rel_type in SYMMETRIC_RELATIONS and target_id in objects:
        return any(r.get("type") == rel_type and r.get("object") == obj["id"]
                   for r in objects[target_id].get("relations", []))
    return False


def object_matches(obj: dict, key: str, value: Any, objects: dict[str, dict]) -> bool:
    if key in RELATION_KEYS:
        return has_relation(obj, key, str(value), objects)
    if key == "use":
        return any(normalize_answer(u) == normalize_answer(value) for u in obj.get("use", []))
    actual = get_field(obj, key)
    return actual is not None and normalize_answer(actual) == normalize_answer(value)


def is_known_key(key: str) -> bool:
    return key in PLAIN_KEYS or key in RELATION_KEYS or key.startswith("attributes.")


# ---- 場景檢查 -------------------------------------------------------------
def check_scene(scene: Any, report: Report) -> dict[str, dict]:
    if not isinstance(scene, dict) or not isinstance(scene.get("objects"), list):
        report.add("SCHEMA_ERROR", "scene.json 必須是物件，且包含 objects 陣列。")
        return {}
    objects: dict[str, dict] = {}
    for index, obj in enumerate(scene["objects"], start=1):
        if not isinstance(obj, dict):
            report.add("SCHEMA_ERROR", f"第 {index} 個物品不是物件。")
            continue
        for name, kind in OBJECT_FIELDS.items():
            if not isinstance(obj.get(name), kind):
                report.add("SCHEMA_ERROR", f"物品 {obj.get('id', index)} 的 {name} 缺少或型別錯誤（需要 {kind.__name__}）。")
        if obj.get("visibility") not in (None, *VISIBILITY):
            report.add("SCHEMA_ERROR", f"物品 {obj.get('id', index)} 的 visibility 只能是 {'、'.join(VISIBILITY)}。")
        obj_id = obj.get("id")
        if isinstance(obj_id, str):
            if obj_id in objects:
                report.add("SCHEMA_ERROR", f"物品 ID 重複：{obj_id}。")
            objects[obj_id] = obj
    for obj in objects.values():
        for rel in obj.get("relations", []) or []:
            if rel.get("type") not in RELATION_KEYS:
                report.add("SCHEMA_ERROR", f"物品 {obj['id']} 的關係類型 {rel.get('type')!r} 不在允許清單。")
            if rel.get("object") not in objects:
                report.add("UNKNOWN_OBJECT", f"物品 {obj['id']} 的關係指向不存在的物品 {rel.get('object')!r}。")
    for photo in scene.get("photos", []) or []:
        for obj_id in photo.get("shows", []) or []:
            if obj_id not in objects:
                report.add("UNKNOWN_OBJECT", f"照片 {photo.get('file')} 標記看得到不存在的物品 {obj_id!r}。")
    return objects


def visible_in_photos(scene: dict[str, Any]) -> set[str]:
    """遠端示範模式：答案在照片裡看得清楚的物品。"""
    return {obj_id for photo in scene.get("photos", []) or [] for obj_id in photo.get("shows", []) or []}


# ---- 關卡檢查 -------------------------------------------------------------
def check_level_schema(level: Any, index: int, report: Report) -> bool:
    if not isinstance(level, dict):
        report.add("SCHEMA_ERROR", f"第 {index} 個關卡不是物件。", step=index)
        return False
    ok = True
    for name, kind in LEVEL_FIELDS.items():
        if not isinstance(level.get(name), kind) or isinstance(level.get(name), bool) and kind is int:
            report.add("SCHEMA_ERROR", f"欄位 {name} 缺少或型別錯誤（需要 {kind.__name__}）。", step=index)
            ok = False
    if not ok:
        return False
    if not level["clue"].strip():
        report.add("SCHEMA_ERROR", "線索文字是空的。", step=index)
    hints = level["hints"]
    if not 1 <= len(hints) <= 3 or not all(isinstance(h, str) and h.strip() for h in hints):
        report.add("SCHEMA_ERROR", "分層提示需要 1–3 則非空白文字。", step=index)
    if "hint_image" in level and not (isinstance(level["hint_image"], str) and level["hint_image"].strip()):
        report.add("SCHEMA_ERROR", "hint_image 必須是照片的相對路徑。", step=index)
    if not level["references"]:
        report.add("SCHEMA_ERROR", "references 至少要有一個物品。", step=index)
        return False
    return True


def resolve_value(value: Any, step: int, answers: dict[int, str], report: Report) -> tuple[bool, Any]:
    """把 "$step1" 換成第 1 關答案；引用自己或之後的關卡屬於依賴錯誤。"""
    if not isinstance(value, str):
        return True, value
    match = STEP_REF.match(value)
    if not match:
        return True, value
    ref_step = int(match.group(1))
    if ref_step >= step or ref_step not in answers:
        report.add("BAD_DEPENDENCY", f"使用了第 {ref_step} 關的答案，但玩家在第 {step} 關時還拿不到。",
                   step=step, ref_step=ref_step)
        return False, None
    return True, answers[ref_step]


def check_references(level: dict, step: int, objects: dict[str, dict],
                     answers: dict[int, str], report: Report) -> None:
    confirmed = [o for o in objects.values() if o.get("confirmed")]
    warned_movable: set[str] = set()
    for ref in level["references"]:
        obj_id = ref.get("object_id") if isinstance(ref, dict) else None
        constraints = ref.get("constraints") if isinstance(ref, dict) else None
        if obj_id not in objects:
            report.add("UNKNOWN_OBJECT", f"引用了場景中不存在的物品 {obj_id!r}。", step=step, object_id=obj_id)
            continue
        obj = objects[obj_id]
        if not obj.get("confirmed"):
            report.add("UNCONFIRMED_OBJECT", f"「{obj['name']}」尚未經主持人確認，不能出題。", step=step, object_id=obj_id)
            continue
        if not isinstance(constraints, dict) or not constraints:
            report.add("SCHEMA_ERROR", f"指向「{obj['name']}」的條件是空的，玩家無從判斷。", step=step, object_id=obj_id)
            continue

        resolved: dict[str, Any] = {}
        usable = True
        for key, raw in constraints.items():
            if not is_known_key(key):
                report.add("SCHEMA_ERROR", f"不認得的條件欄位 {key!r}。", step=step, key=key)
                usable = False
                continue
            ok, value = resolve_value(raw, step, answers, report)
            if not ok:
                usable = False
                continue
            if key in RELATION_KEYS and value not in objects:
                report.add("UNKNOWN_OBJECT", f"關係條件 {key} 指向不存在的物品 {value!r}。", step=step)
                usable = False
                continue
            resolved[key] = value
        if not usable:
            continue

        matches = [o for o in confirmed
                   if all(object_matches(o, k, v, objects) for k, v in resolved.items())]
        shown = "、".join(f"{k}={v}" for k, v in resolved.items())
        if not matches:
            report.add("NO_MATCH", f"條件（{shown}）在場景中找不到任何物品。", step=step, object_id=obj_id)
        elif len(matches) > 1:
            names = "、".join(f"{o['name']}({o['id']})" for o in matches)
            report.add("AMBIGUOUS_TARGET", f"條件（{shown}）同時符合 {len(matches)} 個物品：{names}。請加入能區分它們的條件。",
                       step=step, object_id=obj_id, candidates=[o["id"] for o in matches])
        elif matches[0]["id"] != obj_id:
            report.add("WRONG_TARGET", f"條件（{shown}）指向「{matches[0]['name']}」，不是預期的「{obj['name']}」。",
                       step=step, object_id=obj_id, matched=matches[0]["id"])

        if obj.get("movable") and obj_id not in warned_movable:
            warned_movable.add(obj_id)
            report.add("MOVABLE_OBJECT", f"「{obj['name']}」可能被移動，遊戲開始前請確認位置。",
                       step=step, severity="warning", object_id=obj_id)


def check_answer(level: dict, step: int, objects: dict[str, dict], report: Report) -> None:
    source = level["answer_source"]
    obj_id = source.get("object_id")
    referenced = {r.get("object_id") for r in level["references"] if isinstance(r, dict)}
    if obj_id not in objects:
        report.add("UNKNOWN_OBJECT", f"答案來源指向不存在的物品 {obj_id!r}。", step=step)
        return
    obj = objects[obj_id]
    if obj_id not in referenced:
        report.add("ANSWER_SOURCE_NOT_REFERENCED", f"答案來自「{obj['name']}」，但線索沒有帶玩家找到它。", step=step)
    if obj.get("dynamic"):
        report.add("DYNAMIC_ANSWER", f"「{obj['name']}」的內容會隨時間改變，不能當答案來源。", step=step, object_id=obj_id)
        return
    transform = source.get("transform", "identity")
    if transform not in TRANSFORMS:
        report.add("SCHEMA_ERROR", f"不支援的答案轉換 {transform!r}。", step=step)
        return
    raw = get_field(obj, str(source.get("field", "")))
    derived = apply_transform(raw, transform) if raw is not None else None
    if derived is None:
        report.add("ANSWER_SOURCE_INVALID", f"「{obj['name']}」沒有欄位 {source.get('field')!r}，或無法取出答案。", step=step)
        return
    if not answers_match(derived, level["answer"]):
        report.add("ANSWER_MISMATCH", f"關卡答案寫 {level['answer']!r}，但依場景資料算出來是 {derived!r}。",
                   step=step, expected=derived)

    answer_type = level["answer_type"]
    if answer_type not in ANSWER_TYPES:
        report.add("SCHEMA_ERROR", f"答案類型 {answer_type!r} 不在允許清單。", step=step)
    elif answer_type == "number" and not normalize_answer(level["answer"]).isdigit():
        report.add("SCHEMA_ERROR", "答案類型是數字，但答案不是數字。", step=step)
    elif answer_type == "short_text" and len(level["answer"]) > 10:
        report.add("SCHEMA_ERROR", "短詞答案超過 10 個字。", step=step)
    elif answer_type == "choice" and level["answer"] not in level.get("options", []):
        report.add("SCHEMA_ERROR", "選擇題答案不在 options 裡。", step=step)


def check_safety(level: dict, step: int, objects: dict[str, dict], report: Report) -> None:
    actions = set(level["actions"])
    unknown = actions - SAFE_ACTIONS - TOUCH_ACTIONS
    if unknown:
        report.add("UNSAFE_ACTION", f"動作 {sorted(unknown)} 不在允許清單（只允許觀察、計數、閱讀；碰觸需主持人允許）。", step=step)
    if actions & TOUCH_ACTIONS:
        for ref in level["references"]:
            obj = objects.get(ref.get("object_id")) if isinstance(ref, dict) else None
            if obj is None:
                continue
            if not obj.get("touchable"):
                report.add("UNSAFE_ACTION", f"要求碰觸「{obj['name']}」，但主持人標記為只能觀察。", step=step, object_id=obj["id"])
            if obj.get("category") in HAZARD_CATEGORIES:
                report.add("UNSAFE_ACTION", f"「{obj['name']}」屬於危險類別，不允許碰觸。", step=step, object_id=obj["id"])


JARGON_PATTERN = re.compile(r"attributes|obj_\d+|\b[A-Za-z]+_[A-Za-z_]+\b|欄位|屬性|answer_source|transform")


def jargon_in_text(level: dict) -> list[str]:
    """線索與提示裡的程式用語：欄位路徑、物品 id、snake_case 名稱、答案欄位的英文名稱。"""
    texts = [level.get("clue", "")] + [h for h in level.get("hints", []) if isinstance(h, str)]
    found: list[str] = []
    for text in texts:
        found += JARGON_PATTERN.findall(text)
        leaf = str((level.get("answer_source") or {}).get("field", "")).split(".")[-1]
        if leaf.startswith("attributes"):
            leaf = ""
        if len(leaf) >= 3 and leaf not in ("text", "count") and re.search(rf"\b{re.escape(leaf)}\b", text, re.I):
            found.append(leaf)
    return sorted(set(found))


_CN_DIGITS = "零一二三四五六七八九"
# 數量的寫法：數字或中文數字後面接量詞，例如「兩個」「四把」「3 盞」「四鍵」
_COUNTERS = "個把盞張塊顆隻台支片扇排層組對鍵聯格孔條根面座位"
COUNT_LABEL_WORDS = ("總數", "數量", "幾個", "數數", "共有")


def number_words(n: int) -> set[str]:
    """0–99 的整數可能的寫法：阿拉伯數字、中文數字；2 另外有「兩」「雙」。"""
    words = {str(n)}
    if 0 <= n < 10:
        words.add(_CN_DIGITS[n])
    elif n < 100:
        tens, ones = divmod(n, 10)
        words.add(("" if tens == 1 else _CN_DIGITS[tens]) + "十" + (_CN_DIGITS[ones] if ones else ""))
    if n == 2:
        words |= {"兩", "雙"}
    return words


def quantity_mentions(text: str, n: int) -> list[str]:
    """文字裡用數量說出 n 的地方，例如答案是 2 時的「兩個按鈕」「雙聯」「2 盞」。"""
    found = []
    for word in sorted(number_words(n), key=len, reverse=True):
        if word == "雙":
            pattern = r"雙"
        elif word.isdigit():
            pattern = rf"(?<!\d){word}\s*[{_COUNTERS}]"
        else:
            pattern = rf"(?<![一二三四五六七八九十兩]){word}[{_COUNTERS}]"
        found += re.findall(pattern, text)
    return sorted(set(found))


def is_count_answer(obj: dict | None, source: dict) -> bool:
    """這關的答案是不是「數數量」：count 欄位，或主持人說明寫著總數、數量。"""
    path = str(source.get("field", ""))
    if path == "count" or path.rsplit(".", 1)[-1].endswith("count"):
        return True
    label = ((obj or {}).get("answer_labels") or {}).get(path, "")
    return any(word in label for word in COUNT_LABEL_WORDS)


def answer_in_name(obj: dict, source: dict, answer: str) -> list[str]:
    """數數量的關卡，物品名稱本身就說出答案（例如數「雙聯開關」有幾個按鈕、數「四鍵開關」有幾個鍵）。"""
    if not answer.isdigit() or not is_count_answer(obj, source):
        return []
    n = int(answer)
    return [w for w in number_words(n) if not w.isdigit() and w in obj.get("name", "")] + \
           ([str(n)] if re.search(rf"(?<!\d){n}(?!\d)", obj.get("name", "")) else [])


def input_instruction(level: dict, obj: dict | None) -> str:
    """每關固定顯示的白話輸入說明，由程式依答案來源產生：不經過 AI，也不提物品名稱。
    2026-12-20 遊玩發現玩家常不知道「要輸入什麼」（整個號碼還是最後一位），所以不再交給線索去說。"""
    source = level.get("answer_source") or {}
    answer = str(level.get("answer", ""))
    transform = source.get("transform", "identity")
    if not answer.isdigit():
        return f"答案是一段文字（{len(answer)} 個字），照物品上寫的輸入。"
    if transform == "last_digit":
        return "答案是 1 位數字：找到的號碼或數字的最後一位。"
    if transform == "digits":
        return f"答案是 {len(answer)} 位數字：把找到的所有數字，依照順序連在一起輸入（英文字母不用輸入）。"
    if is_count_answer(obj, source):
        return "答案是一個數字：數一數總共有幾個。"
    return f"答案是 {len(answer)} 位數字：把找到的數字完整輸入。"


def check_wording(level: dict, step: int, objects: dict[str, dict], report: Report) -> None:
    clue = level["clue"]
    for ref in level["references"]:
        obj = objects.get(ref.get("object_id")) if isinstance(ref, dict) else None
        if obj is None:
            continue
        for word in {obj["name"], obj["category"]}:
            if len(word) >= 2 and word in clue:
                report.add("NAME_LEAK", f"線索直接寫出「{word}」，難度可能太低；若這關的重點是閱讀而非尋找，可以保留。",
                           step=step, severity="warning", word=word)
    jargon = jargon_in_text(level)
    if jargon:
        report.add("JARGON_IN_TEXT", f"線索或提示出現程式用語 {jargon}，玩家看不懂；請改成現場看得到的描述。",
                   step=step, words=jargon)
    texts = [("線索", clue)] + [(f"第 {i} 層提示", h) for i, h in enumerate(level.get("hints", []), 1) if isinstance(h, str)]
    sides = [name for name, text in texts if re.search(r"[左右](?!右)", text)]
    if sides:
        report.add("DIRECTION_WORD", f"{'、'.join(sides)}用了左右；玩家站的方向不同就會相反，"
                   "請改成旁邊、上方、之間或靠近哪個固定的東西。", step=step, severity="warning")
    answer = str(level["answer"]).strip()
    source = level.get("answer_source") or {}
    target = objects.get(source.get("object_id"))
    counting = is_count_answer(target, source)
    hints = [h for h in level.get("hints", []) if isinstance(h, str)]
    if answer and answer in clue:
        report.add("ANSWER_IN_CLUE", f"線索文字裡出現答案「{answer}」。", step=step,
                   severity="error" if counting else "warning")
    elif answer.isdigit() and int(answer) < 100:
        # 用中文數字或量詞說出答案，例如答案 2 時寫「兩個按鈕」
        where = [(name, quantity_mentions(text, int(answer)))
                 for name, text in [("線索", clue)] + [(f"第 {i} 層提示", h) for i, h in enumerate(hints, 1)]]
        where = [(name, words) for name, words in where if words]
        if where:
            places = "；".join(f"{name}寫了「{'、'.join(words)}」" for name, words in where)
            report.add("ANSWER_IN_CLUE",
                       f"答案是 {answer}，但{places}，玩家不用數就知道答案。" if counting
                       else f"線索或提示裡用數量寫出了答案 {answer}（{places}），請確認不是洩題。",
                       step=step, severity="error" if counting else "warning")
    # 提示裡寫出答案：例如答案 0203，第 2 層提示寫「門牌上寫有 B0203」（1 位數的答案太常見，只看上面的量詞規則）
    leaks = [i for i, h in enumerate(hints, 1)
             if len(answer) >= 2 and re.search(rf"(?<!\d){re.escape(answer)}(?!\d)", h)]
    raw = get_field(target, source.get("field", "")) if target is not None else None
    raw = str(raw).strip() if raw is not None and not isinstance(raw, bool) else ""
    if raw and raw != answer and len(raw) >= 2:
        # 答案取最後一位或數字時，前兩層提示直接寫出完整數值，等於把答案告訴玩家
        leaks += [i for i, h in enumerate(hints[:2], 1) if raw in h and i not in leaks]
    if leaks and not (answer and answer in clue):
        report.add("ANSWER_IN_CLUE", f"第 {'、'.join(map(str, sorted(leaks)))} 層提示寫出了答案"
                   f"{'（或答案所在的完整數值「' + raw + '」）' if raw and raw != answer else ''}，"
                   "提示要引導玩家去看，不要直接給答案。", step=step,
                   severity="error" if counting else "warning")
    if target is not None and target.get("visibility") == "不顯眼" and target.get("region") \
            and not location_in_text(target["region"], clue):
        report.add("VAGUE_HIDDEN_TARGET", f"目標「不顯眼」（{target['name']}），線索卻沒有直接說出位置「{target['region']}」；"
                   "小而不顯眼的東西只靠比喻，玩家會毫無頭緒。請在線索裡用白話寫出位置。", step=step, severity="warning")
    elif target is not None and target.get("region") and not location_in_text(target["region"], clue):
        report.add("CLUE_NO_LOCATION", f"線索沒有說出「{target['name']}」的位置「{target['region']}」。"
                   "第一次來的玩家可能不認識這種東西，也不知道它通常在哪裡；請在線索裡用白話寫出位置。",
                   step=step, severity="warning")
    if target is not None:
        named = answer_in_name(target, source, answer)
        if named:
            report.add("ANSWER_IN_NAME", f"這關要數「{target['name']}」的數量，但名稱裡的「{'、'.join(named)}」"
                       f"已經說出答案 {answer}；請換一個物品或換一個答案欄位。", step=step, words=named)


# ---- 主程式 ---------------------------------------------------------------
def verify(scene: Any, game: Any, remote: bool = False) -> Report:
    """remote=True 時多檢查一項：答案所在的物品必須在某張場景照片裡看得清楚。"""
    report = Report()
    objects = check_scene(scene, report)
    if not isinstance(game, dict) or not isinstance(game.get("levels"), list) or not game["levels"]:
        report.add("SCHEMA_ERROR", "game.json 必須包含非空的 levels 陣列。")
        return report
    if game.get("scene_id") != (scene or {}).get("scene_id"):
        report.add("SCHEMA_ERROR", "game.json 的 scene_id 與 scene.json 不一致。")

    steps = [lv.get("step") if isinstance(lv, dict) else None for lv in game["levels"]]
    if steps != list(range(1, len(steps) + 1)):
        report.add("BAD_DEPENDENCY", f"關卡編號必須從 1 開始連續，目前是 {steps}。")

    answers: dict[int, str] = {}
    used_by: dict[str, int] = {}
    for index, level in enumerate(game["levels"], start=1):
        if not check_level_schema(level, index, report):
            continue
        step = level["step"]
        check_references(level, step, objects, answers, report)
        check_answer(level, step, objects, report)
        check_safety(level, step, objects, report)
        check_wording(level, step, objects, report)
        if remote:
            obj_id = level["answer_source"].get("object_id")
            if obj_id in objects and obj_id not in visible_in_photos(scene):
                report.add("REMOTE_NOT_VISIBLE", f"遠端模式的照片裡看不清楚「{objects[obj_id]['name']}」的答案；"
                           "請改用照片看得清楚的物品，或補拍近拍並在 photos 的 shows 標記。", step=step, object_id=obj_id)
        answers[step] = level["answer"]
        used = level["answer_source"].get("object_id")
        if used in used_by:
            report.add("REPEATED_OBJECT", f"第 {used_by[used]} 關已經用過「{objects.get(used, {}).get('name', used)}」；"
                       "每一關請用不同的物品。", step=step, object_id=used)
        else:
            used_by[used] = step

    code_from = game.get("final_code_from")
    final_code = game.get("final_code")
    if not isinstance(code_from, list) or not isinstance(final_code, str):
        report.add("SCHEMA_ERROR", "需要 final_code（文字）與 final_code_from（關卡編號陣列）。")
    elif any(s not in answers for s in code_from):
        report.add("BAD_DEPENDENCY", f"最終密碼引用了不存在或未通過格式檢查的關卡：{code_from}。")
    else:
        combined = "".join(normalize_answer(answers[s]) for s in code_from)
        if combined != normalize_answer(final_code):
            report.add("FINAL_CODE_MISMATCH", f"各關答案依序組合是 {combined!r}，但 final_code 寫 {final_code!r}。")
    return report


def verify_files(scene_path: str | Path, game_path: str | Path, remote: bool = False) -> Report:
    return verify(load_json(scene_path), load_json(game_path), remote=remote)


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--remote"]
    if len(args) != 2:
        print("用法：python -m roomquest.verifier <scene.json> <game.json> [--remote]")
        return 2
    report = verify_files(args[0], args[1], remote="--remote" in argv)
    print(report.to_text())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
