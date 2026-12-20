"""RoomQuest Planner：AI 出題、程式驗題。

流程（對應課程的 AI Agent 設計模式）：
1. Tool Use：Python 先算出「可被唯一指認的物品」與「可以當答案的欄位」，放進 prompt。
2. Planning 第一階段：模型只決定每關用哪個物品、哪組條件、哪個答案欄位。
   答案數值由程式從場景資料計算，不讓模型決定。
3. 程式先驗證計畫（還沒有線索文字）。不通過就 Reflection：
   把錯誤原因退回模型，只重做失敗的關卡；通過的關卡原樣保留（原始需求優先）。
4. Planning 第二階段：模型撰寫線索與分層提示。
5. 組成 game.json 再完整驗證；文字有問題再退回一次。
6. 每次呼叫的 prompt、回覆與驗證結果都寫進 trace，作為報告數據。

另外提供 baseline（一次叫模型直接寫完整 game.json，沒有工具、沒有回饋），
用來比較「直接叫 AI 出題」和「AI 出題、程式驗題」的差別。
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .verifier import Report, answer_in_name, apply_transform, get_field, object_matches, verify, visible_in_photos

DEFAULT_MODEL = "groq:openai/gpt-oss-120b"
SAFE_ACTIONS = ["observe", "count", "read"]
PLACEHOLDER = "（線索待撰寫）"

# 模型呼叫介面：(system_prompt, user_prompt, temperature) -> 回覆文字
LLM = Callable[[str, str, float], str]


class PlannerError(Exception):
    """模型呼叫失敗或回覆無法使用。訊息不含 API key。"""


# ---- 模型 -----------------------------------------------------------------
def _safe_error_text(exc: Exception, limit: int = 300) -> str:
    """錯誤訊息只留前段，並遮蔽任何像金鑰的字串。"""
    text = re.sub(r"gsk_[A-Za-z0-9]+", "gsk_***", str(exc))
    text = re.sub(r"(?i)(bearer\s+)\S+", r"\1***", text)
    return " ".join(text.split())[:limit]


def _retry_wait(message: str, attempt: int) -> float | None:
    """限流（429、rate limit）或暫時性錯誤時回傳要等幾秒；其他錯誤回傳 None（不重試）。"""
    lowered = message.lower()
    if not any(k in lowered for k in ("429", "rate limit", "rate_limit", "too many requests",
                                      "503", "502", "timeout", "timed out", "overloaded")):
        return None
    match = re.search(r"try again in\s+(?:(\d+)m)?([\d.]+)(ms|s)", lowered)
    if match:
        minutes = float(match.group(1) or 0)
        seconds = float(match.group(2)) / (1000 if match.group(3) == "ms" else 1)
        return min(minutes * 60 + seconds + 1.0, 120.0)
    return min(10.0 * (2 ** attempt), 120.0)


def call_with_retry(fn: Callable[[], Any], max_retries: int = 4,
                    sleep: Callable[[float], None] = time.sleep, log: list | None = None) -> Any:
    """執行 fn；遇到限流或暫時性錯誤就等待後重試。最後仍失敗時，錯誤訊息包含原因（已遮蔽金鑰）。"""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            message = f"{type(exc).__name__}: {_safe_error_text(exc)}"
            wait = _retry_wait(message, attempt)
            if wait is None or attempt == max_retries:
                kind = "限流，請放慢速度或稍後再試" if _retry_wait(message, 0) is not None else "請檢查 API key、模型名稱與額度"
                raise PlannerError(f"模型呼叫失敗（{kind}）：{message}") from None
            if log is not None:
                log.append({"retry_after_s": round(wait, 1), "reason": message[:120]})
            sleep(wait)
    raise PlannerError("模型呼叫失敗。")  # pragma: no cover


def make_groq_llm(model: str = DEFAULT_MODEL, max_tokens: int = 4096, max_retries: int = 4) -> LLM:
    """用 AISuite 呼叫 Groq（與課程 notebook 相同）。API key 從環境變數 GROQ_API_KEY 讀取。"""
    if not os.environ.get("GROQ_API_KEY", "").strip():
        raise PlannerError("找不到環境變數 GROQ_API_KEY。Colab 請先從 Secrets 讀出 key 再設定。")
    import aisuite as ai  # 延後匯入：沒有安裝 aisuite 也能跑測試

    client = ai.Client(provider_configs={"groq": {"timeout": 90.0, "max_retries": 0}})

    retries: list[dict] = []

    def call(system: str, user: str, temperature: float) -> str:
        response = call_with_retry(lambda: client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        ), max_retries=max_retries, log=retries)
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise PlannerError("模型沒有回傳文字；可能是輸出上限太小或服務暫時異常。")
        return text.strip()

    call.model = model  # type: ignore[attr-defined]
    call.retries = retries  # type: ignore[attr-defined]  # 每次因限流等待的紀錄，寫進 trace
    return call


def parse_json_reply(text: str) -> dict[str, Any]:
    """從模型回覆取出 JSON 物件；容許外面包了 ```json 區塊。取不出來就報錯，不猜。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise PlannerError("回覆裡找不到 JSON 物件。")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise PlannerError(f"JSON 格式錯誤：{exc.msg}（第 {exc.lineno} 行）") from None
    if not isinstance(data, dict):
        raise PlannerError("JSON 最外層必須是物件。")
    return data


# ---- 工具：Python 計算候選物品 ---------------------------------------------
DEFAULT_LABELS = {"count": "這種物品的總數（要玩家數數看有幾個）", "text": "物品上印的文字"}


def answer_label(obj: dict[str, Any], field_path: str) -> str:
    """主持人寫的中文說明（scene.json 的 answer_labels），例如「公告最後括號裡的分機號碼」。
    count、text 有預設中文說明；其他沒寫時退回欄位名稱（英文，模型可能誤譯，例如把 extension 翻成「副檔名」）。"""
    return (obj.get("answer_labels") or {}).get(field_path) or DEFAULT_LABELS.get(field_path) or field_path


def _answer_sources(obj: dict[str, Any]) -> list[dict[str, str]]:
    """列出這個物品可以當答案的欄位，並由程式先算出答案。"""
    sources: list[dict[str, str]] = []

    def add(field_path: str, transform: str) -> None:
        value = get_field(obj, field_path)
        answer = apply_transform(value, transform) if value is not None else None
        if answer and answer_in_name(obj, {"field": field_path}, answer):
            return  # 數「雙聯開關」有幾個按鈕：名稱已經說出答案，不當候選
        if answer and not any(s["field"] == field_path and s["answer"] == answer for s in sources):
            sources.append({"field": field_path, "transform": transform, "answer": answer,
                            "label": answer_label(obj, field_path)})

    for key, value in (obj.get("attributes") or {}).items():
        path = f"attributes.{key}"
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            add(path, "identity")
        elif isinstance(value, str):
            digits = re.findall(r"\d", value)
            if digits:
                add(path, "last_digit")
                if 2 <= len(digits) <= 4:
                    add(path, "digits")
            if len(value) <= 10:
                add(path, "identity")
    text = obj.get("text")
    if isinstance(text, str) and len(text) <= 10:
        add("text", "identity")
        if re.search(r"\d", text):
            add("text", "last_digit")
    if isinstance(obj.get("count"), int) and obj["count"] > 1:
        add("count", "identity")
    return sources


def _unique_constraint_sets(obj: dict[str, Any], confirmed: list[dict], objects: dict[str, dict],
                            limit: int = 4) -> list[dict[str, Any]]:
    pairs: list[tuple[str, Any]] = [("color", obj["color"]), ("region", obj["region"])]
    pairs += [("use", u) for u in obj.get("use", [])]
    pairs += [(r["type"], r["object"]) for r in obj.get("relations", []) if r.get("object") in objects]
    pairs.append(("category", obj["category"]))  # 放最後：線索容易直接寫出類別名稱
    found: list[dict[str, Any]] = []
    for size in (1, 2):
        for combo in itertools.combinations(pairs, size):
            keys = [k for k, _ in combo]
            if len(set(keys)) < len(keys) and "use" not in keys:
                continue
            constraints = dict(combo) if len(set(keys)) == len(keys) else None
            if constraints is None:
                continue
            matches = [o for o in confirmed if all(object_matches(o, k, v, objects) for k, v in constraints.items())]
            if len(matches) == 1 and matches[0]["id"] == obj["id"]:
                found.append(constraints)
    found.sort(key=lambda c: ("category" in c, len(c)))
    return found[:limit]


def build_candidates(scene: dict[str, Any], remote: bool = False) -> list[dict[str, Any]]:
    """可出題的物品：已確認、內容不會變動、至少一組條件能唯一指認、至少一個答案欄位。
    remote=True（遠端示範模式）時，只留答案在場景照片裡看得清楚的物品。"""
    objects = {o["id"]: o for o in scene["objects"]}
    confirmed = [o for o in scene["objects"] if o.get("confirmed")]
    visible = visible_in_photos(scene) if remote else None
    candidates = []
    for obj in confirmed:
        if obj.get("dynamic") or (visible is not None and obj["id"] not in visible):
            continue
        sources = _answer_sources(obj)
        constraint_sets = _unique_constraint_sets(obj, confirmed, objects)
        if not sources or not constraint_sets:
            continue
        candidates.append({
            "object_id": obj["id"], "name": obj["name"], "category": obj["category"],
            "color": obj["color"], "region": obj["region"], "use": obj.get("use", []),
            "movable": obj.get("movable", False),
            "unique_constraints": constraint_sets,
            "answer_sources": [{"field": s["field"], "transform": s["transform"], "meaning": s["label"]}
                               for s in sources],
        })
    return candidates


# ---- 提示詞 ---------------------------------------------------------------
SYSTEM_PLAN = """你是 RoomQuest 的關卡規劃員。RoomQuest 是在真實教室裡進行的解謎遊戲：玩家讀線索、到現場找到物品，讀出或數出答案。
你只負責「規劃」：決定每一關使用哪個物品、用哪組條件讓玩家找到它、答案來自哪個欄位。
你不寫線索文字，也不決定答案數值；答案由程式從場景資料計算。

規則：
1. 只能使用候選清單裡的 object_id、unique_constraints 和 answer_sources，不能自己發明物品、條件或欄位。
2. constraints 必須完整複製候選清單裡的某一組 unique_constraints；answer_field 與 transform 必須是同一個物品的某一組 answer_sources。
3. 每一關使用不同的物品；actions 只能從 observe、count、read 選。
4. 優先選數字答案（數字欄位，或 transform 為 last_digit、digits），最終密碼是各關答案依序串接。
   幾關之間盡量混合不同玩法：「數數量」（answer_field 為 count，或計數類欄位）與「讀數字」，不要每關都是找標籤讀號碼。
5. 盡量讓關卡分散在不同區域，讓玩家需要移動；movable 為 true 的物品可能被移走，盡量少用。
6. 只輸出一個 JSON 物件，不要其他文字。

輸出格式：
{"levels": [{"step": 1, "object_id": "obj_01", "constraints": {"color": "..."}, "answer_field": "attributes.xxx", "transform": "last_digit", "actions": ["observe", "read"], "idea": "一句話說明這關要玩家做什麼"}]}"""

SYSTEM_WRITE = """你是 RoomQuest 的線索作家。關卡計畫已經通過程式驗證，請為每一關寫一條線索和 3 層提示。

規則：
1. 線索必須讓玩家在現場「只會找到一個」目標：計畫中的每一個條件（顏色、區域、用途、相對位置）都要寫進線索，可以換成自然的說法。
2. 線索不可以直接寫出物品名稱或類別名稱，改用外觀、位置或用途描述。
3. 線索要說清楚玩家要做什麼：讀哪裡的數字、數什麼、取第幾個字。
4. 線索不可以寫出答案。要數數量的關卡（what_to_read 是總數或數量），線索與提示都不能用任何方式說出那個數量：
   阿拉伯數字、中文數字、「兩」「雙」都不行，也不要用數量描述物品（例如不要寫「四鍵」「兩個按鈕」）。
5. 外觀只能用計畫裡給的資訊（顏色、位置、用途、appearance）；資料沒寫的形狀、材質、大小不要自己補（例如不要說它是圓的）。
   位置不要用左、右（玩家站的方向不同就會相反）；條件裡寫了左右，請改成「旁邊」「上方」「之間」或靠近哪個固定的東西。
6. 3 層提示一層比一層具體，而且三層都用白話、不用比喻：第 1 層說大概在哪一區（例如「教室前面、黑板附近」）；
   第 2 層說明確位置與外觀（顏色、旁邊有什麼）；第 3 層用一般人會說的日常名稱說出物品，並說要讀或要數什麼（仍不寫答案）。
   玩家可能不認識這種東西：第 3 層不能只寫名稱，要同時說外觀與用途（例如「黑板上方橫著的長條盒子，投影布幕收在裡面」）。
   不要用一般人不懂的專有名詞（例如「網路孔面板」要說成「牆上插網路線的小面板」）。最後還有一張照片提示由程式附上。
   畫面上也會由程式另外顯示一行「要輸入什麼」，線索與提示不能和它矛盾。
   每一關的線索都要用白話寫出 target_region 的位置（地標加方位，例如「黑板正下方」），不能假設玩家知道這種東西通常放在哪裡。
   target_visibility 是第一次來、叫不出這東西名字的玩家，能不能一眼找到它並看清要讀的地方：
   「不顯眼」的關卡線索不用比喻，直接寫位置與外觀；越不顯眼，線索越要具體。
   線索與提示都不可以出現程式用語（例如英文欄位名稱、obj_01、「欄位」「屬性」）；what_to_read 說明的就是玩家在現場要讀的東西。
7. 使用台灣習慣的繁體中文；每條線索 60 字以內，口吻符合遊戲主題。
8. 只輸出一個 JSON 物件，不要其他文字。

輸出格式：
{"title": "遊戲名稱", "story": "兩句以內的開場故事，並提醒只需要觀察、不要觸碰設備", "levels": [{"step": 1, "clue": "...", "hints": ["...", "...", "..."]}]}"""

SYSTEM_BASELINE = """你是解謎遊戲設計師。根據教室的場景資料，直接設計一個在現場進行的連鎖解謎遊戲，輸出完整的 game.json。
玩家會讀線索、在教室找到物品，讀出或數出答案；最終密碼是各關答案依序串接。
只輸出一個 JSON 物件，不要其他文字。格式如下：
{"title": "...", "story": "...", "levels": [{"step": 1, "clue": "...", "references": [{"object_id": "obj_01", "constraints": {"color": "...", "region": "..."}}], "actions": ["observe", "read"], "answer_type": "number", "answer": "...", "answer_source": {"object_id": "obj_01", "field": "attributes.xxx", "transform": "identity 或 last_digit 或 digits"}, "hints": ["...", "...", "..."]}], "final_code": "...", "final_code_from": [1, 2, 3]}
constraints 可用的欄位：category、color、region、use、count、text、attributes.*，以及關係 on、in、under、next_to（值為物品 id）。"""

RIDDLE_RULES = """線索風格：謎語（以下規則優先於上面的第 1、3、7 條；第 4、5、6 條照樣遵守）
0. target_visibility 為「不顯眼」的關卡不要用謎語，照第 6 條的白話寫；謎語留給「明顯」「普通」的物品。
   其他關卡：線索的第一句先用白話說出大概位置（例如「黑板正下方的牆上」「窗邊角落高處」），讓玩家知道往哪裡看；
   比喻只用來形容物品本身，不能讓人以為是另一種東西（例如面板不能說成「小門」、箱子不能說成「倉庫」）。
1. 不要寫成直白的說明。用謎語、比喻、擬人或諧音描述目標物品，讓玩家先「猜出」是哪個東西；
   conditions_to_include 的每個條件（顏色、位置、用途、相對位置）都要能從謎面推出來，可以藏在比喻裡。
   appearance 是物品的其他外觀與用途，可以拿來編謎面。
2. 謎語只用來找物品。要讀或要數什麼仍然要說清楚（例如「數數看共有幾個」「牠額頭上的號碼」），答案本身不能變成猜謎。
3. 諧音只能用在線索文字裡，答案不能依賴諧音。
4. 謎語只用在線索。3 層提示照上面第 6 條，全部用白話、一層比一層具體，不要再用比喻。
5. 每條線索 80 字以內，讀起來要像一道謎題，而不是說明書。
6. 比喻不能借用現場可能真的存在、會被誤認的東西。例如開關的「鍵」不要說成「鑰匙」，玩家會真的去找鑰匙；
   比喻之後，提示要能把玩家帶回正確的物品。"""

STYLES = {"plain": "直述", "riddle": "謎語"}
REWRITE_WARNINGS = {"ANSWER_IN_CLUE", "DIRECTION_WORD", "VAGUE_HIDDEN_TARGET", "CLUE_NO_LOCATION"}  # 這些警告也會讓寫作退回一次

TRANSFORM_WORDS = {"identity": "整個值", "last_digit": "最後一個數字", "digits": "其中所有數字依序組合"}


# ---- 產生結果與紀錄 --------------------------------------------------------
@dataclass
class GenerationResult:
    game: dict[str, Any] | None
    report: Report | None
    mode: str
    api_calls: int = 0
    plan_revisions: int = 0
    write_revisions: int = 0
    first_plan_codes: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        return self.report is not None and self.report.passed

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "passed": self.passed, "api_calls": self.api_calls,
            "plan_revisions": self.plan_revisions, "write_revisions": self.write_revisions,
            "first_plan_error_codes": self.first_plan_codes,
            "final_error_codes": [i.code for i in self.report.errors] if self.report else [],
            "final_warning_codes": [i.code for i in self.report.warnings] if self.report else [],
            "error": self.error, "seconds": round(self.seconds, 1),
        }

    def save(self, log_dir: str | Path) -> Path:
        """把整個生成過程存成 JSON（不含 API key），作為報告數據。"""
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        name = (self.game or {}).get("game_id") or f"{self.mode}-{time.strftime('%Y%m%d-%H%M%S')}"
        path = log_dir / f"{name}.json"
        payload = {"summary": self.summary(), "game": self.game,
                   "report": self.report.to_dict() if self.report else None, "trace": self.trace}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


class _Session:
    """包住模型呼叫：計數、JSON 解析失敗時重試一次、寫入 trace。"""

    def __init__(self, llm: LLM, result: GenerationResult):
        self.llm, self.result = llm, result

    def ask_json(self, stage: str, system: str, user: str, temperature: float) -> dict[str, Any]:
        prompt = user
        for attempt in (1, 2):
            self.result.api_calls += 1
            retry_log = getattr(self.llm, "retries", None)
            before = len(retry_log) if retry_log is not None else 0
            reply = self.llm(system, prompt, temperature)
            entry = {"stage": stage, "attempt": attempt, "temperature": temperature,
                     "user_prompt": prompt, "reply": reply}
            if retry_log is not None and len(retry_log) > before:
                entry["rate_limit_waits"] = retry_log[before:]
            try:
                data = parse_json_reply(reply)
                entry["parsed"] = True
                self.result.trace.append(entry)
                return data
            except PlannerError as exc:
                entry.update(parsed=False, parse_error=str(exc))
                self.result.trace.append(entry)
                prompt = f"{user}\n\n上一次的回覆無法解析：{exc}\n請只輸出一個 JSON 物件，不要任何其他文字。"
        raise PlannerError(f"{stage}：模型連續兩次沒有輸出合法 JSON。")


# ---- 組裝 -----------------------------------------------------------------
def _plan_levels(plan: dict[str, Any]) -> list[dict[str, Any]]:
    levels = plan.get("levels")
    if not isinstance(levels, list) or not levels:
        raise PlannerError("計畫缺少 levels 陣列。")
    return [lv if isinstance(lv, dict) else {} for lv in levels]


def hint_photo(scene: dict[str, Any], obj_id: str | None) -> str | None:
    """最後一層提示的照片：看得到這個物品的場景照片裡，同時入鏡物品最少（最聚焦）的那張。
    路徑相對於 generated/ 資料夾。AI 出題原本沒有照片提示，2026-12-20 遊玩時玩家用完文字提示仍找不到。"""
    obj = next((o for o in scene.get("objects", []) if o["id"] == obj_id), None)
    if obj is None:
        return None
    seen = set(obj.get("seen_in") or [])
    photos = [p for p in scene.get("photos", [])
              if obj_id in (p.get("shows") or []) or Path(p["file"]).name in seen]
    if not photos:
        return None
    best = min(photos, key=lambda p: (len(p.get("shows") or []) or 99, p["file"]))
    return f"../{best['file']}"


def build_game(scene: dict[str, Any], plan_levels: list[dict[str, Any]],
               texts: dict[int, dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    """把計畫與文字組成 game.json；答案由程式依 answer_source 從場景資料計算。"""
    objects = {o["id"]: o for o in scene["objects"]}
    levels = []
    for step, plan in enumerate(plan_levels, start=1):
        obj_id = plan.get("object_id")
        source = {"object_id": obj_id, "field": plan.get("answer_field", ""),
                  "transform": plan.get("transform", "identity")}
        raw = get_field(objects[obj_id], source["field"]) if obj_id in objects and source["field"] else None
        answer = (apply_transform(raw, source["transform"]) if raw is not None else None) or ""
        actions = plan.get("actions") if isinstance(plan.get("actions"), list) else ["observe"]
        text = texts.get(step, {})
        photo = hint_photo(scene, obj_id)
        levels.append({
            "step": step,
            "clue": text.get("clue", PLACEHOLDER),
            "references": [{"object_id": obj_id, "constraints": plan.get("constraints") or {}}],
            "actions": actions,
            "answer_type": "number" if answer.isdigit() else "short_text",
            "answer": answer,
            "answer_source": source,
            "hints": text.get("hints", [PLACEHOLDER]),
            **({"hint_image": photo} if photo else {}),
        })
    return {
        "game_id": meta["game_id"], "scene_id": scene["scene_id"],
        "title": meta.get("title", "RoomQuest"), "status": "測試中", "approval": "待主持人核准",
        "story": meta.get("story", ""), "levels": levels,
        "final_code": "".join(lv["answer"] for lv in levels),
        "final_code_from": [lv["step"] for lv in levels],
        "generated_by": meta.get("generated_by", {}),
    }


def _writer_brief(scene: dict[str, Any], plan_levels: list[dict[str, Any]], steps: list[int],
                  style: str = "plain") -> list[dict[str, Any]]:
    objects = {o["id"]: o for o in scene["objects"]}
    brief = []
    for step in steps:
        plan = plan_levels[step - 1]
        obj = objects[plan["object_id"]]
        conditions = {}
        for key, value in (plan.get("constraints") or {}).items():
            conditions[key] = f"{objects[value]['name']}（{value}）" if value in objects else value
        brief.append({
            "step": step, "target_name_do_not_write": obj["name"], "target_category_do_not_write": obj["category"],
            "conditions_to_include": conditions,
            "what_to_read": f"{answer_label(obj, plan['answer_field'])}的{TRANSFORM_WORDS.get(plan.get('transform', 'identity'), '值')}",
            "object_text_on_site": obj.get("text"), "actions": plan.get("actions"), "idea": plan.get("idea", ""),
            "target_visibility": obj.get("visibility", "普通"), "target_region": obj.get("region", ""),
        })
        if style == "riddle":  # 編謎面用的素材（不含答案欄位）
            brief[-1]["appearance"] = {"color": obj.get("color"), "region": obj.get("region"),
                                       "use": obj.get("use", []), "movable": obj.get("movable", False)}
    return brief


def writer_system(style: str) -> str:
    if style not in STYLES:
        raise ValueError(f"線索風格只能是 {', '.join(STYLES)}。")
    return SYSTEM_WRITE + ("\n\n" + RIDDLE_RULES if style == "riddle" else "")


def _apply_texts(reply: dict[str, Any], steps: list[int], texts: dict[int, dict[str, Any]]) -> list[int]:
    """把模型寫的文字放進 texts；回傳缺漏或格式不對的關卡。"""
    by_step = {lv.get("step"): lv for lv in reply.get("levels", []) if isinstance(lv, dict)}
    missing = []
    for step in steps:
        lv = by_step.get(step, {})
        clue, hints = lv.get("clue"), lv.get("hints")
        if isinstance(clue, str) and clue.strip() and isinstance(hints, list) and hints and all(isinstance(h, str) and h.strip() for h in hints):
            texts[step] = {"clue": clue.strip(), "hints": [h.strip() for h in hints[:3]]}
        else:
            missing.append(step)
    return missing


# ---- 主流程 ---------------------------------------------------------------
def generate(scene: dict[str, Any], llm: LLM, n_levels: int = 3, max_revisions: int = 2,
             theme: str | None = None, model_name: str | None = None, remote: bool = False,
             seed: int | None = None, style: str = "plain") -> GenerationResult:
    """AI 出題、程式驗題。max_revisions=0 即「沒有 Reflection」的對照組。
    remote=True 時，只用照片看得清楚的物品出題，驗證也加上照片檢查。"""
    mode = "pipeline" if max_revisions > 0 else "pipeline_no_reflection"
    system_write = writer_system(style)
    result = GenerationResult(game=None, report=None, mode=mode)
    started = time.time()
    session = _Session(llm, result)
    meta = {"game_id": f"{scene['scene_id']}-gen-{time.strftime('%Y%m%d-%H%M%S')}",
            "generated_by": {"mode": mode, "model": model_name or getattr(llm, "model", "unknown"),
                             "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "theme": theme,
                             "remote_ready": remote, "style": style}}
    seed = random.randrange(10**6) if seed is None else seed
    meta["generated_by"]["seed"] = seed
    try:
        candidates = build_candidates(scene, remote=remote)
        random.Random(seed).shuffle(candidates)  # 候選順序會影響模型挑選；打亂順序讓每次出題更多樣
        if len(candidates) < n_levels:
            raise PlannerError(f"可出題的物品只有 {len(candidates)} 個，不足 {n_levels} 關；請主持人補充或確認更多物品。")
        candidate_json = json.dumps(candidates, ensure_ascii=False, indent=1)
        context = (f"場景：{scene.get('title', scene['scene_id'])}\n遊戲範圍：{scene.get('play_area', '未指定')}\n"
                   f"遊戲主題：{theme or '不限'}\n請規劃 {n_levels} 關。\n\n"
                   f"候選物品（由 Python 計算，每組 unique_constraints 都已確認在場景中只對應一個物品）：\n{candidate_json}")

        # 第一階段：規劃，並在寫字之前先驗證
        plan_levels = _plan_levels(session.ask_json("plan", SYSTEM_PLAN, context, 0.7))[:n_levels]
        report = verify(scene, build_game(scene, plan_levels, {}, meta), remote=remote)
        result.first_plan_codes = [i.code for i in report.errors]
        while not report.passed and result.plan_revisions < max_revisions:
            failed = report.failed_steps() or list(range(1, len(plan_levels) + 1))
            user = (f"{context}\n\n你上一版的計畫：\n{json.dumps({'levels': plan_levels}, ensure_ascii=False)}\n\n"
                    f"{report.to_feedback()}\n請輸出完整的 levels（共 {n_levels} 關），只修改第 {failed} 關。")
            revised = _plan_levels(session.ask_json("plan_revision", SYSTEM_PLAN, user, 0.4))
            revised_by_step = {i: lv for i, lv in enumerate(revised, start=1)}
            # 原始需求優先：已通過的關卡一律保留原樣，即使模型改了它
            plan_levels = [revised_by_step.get(s, plan_levels[s - 1]) if s in failed else plan_levels[s - 1]
                           for s in range(1, len(plan_levels) + 1)]
            result.plan_revisions += 1
            report = verify(scene, build_game(scene, plan_levels, {}, meta), remote=remote)
        result.trace.append({"stage": "plan_verified", "passed": report.passed, "report": report.to_dict(),
                             "plan": plan_levels})

        # 第二階段：寫線索與提示
        steps = list(range(1, len(plan_levels) + 1))
        texts: dict[int, dict[str, Any]] = {}
        write_user = (f"遊戲主題：{theme or '不限'}\n遊戲範圍：{scene.get('play_area', '未指定')}\n"
                      f"關卡計畫：\n{json.dumps(_writer_brief(scene, plan_levels, steps, style), ensure_ascii=False, indent=1)}")
        written = session.ask_json("write", system_write, write_user, 0.8)
        meta["title"] = str(written.get("title") or meta.get("title", "RoomQuest"))
        meta["story"] = str(written.get("story") or "")
        missing = _apply_texts(written, steps, texts)
        game = build_game(scene, plan_levels, texts, meta)
        report = verify(scene, game, remote=remote)

        # 文字回饋：缺漏、驗證錯誤、或線索寫出答案時，退回一次
        needs_rewrite = sorted(set(missing) | set(report.failed_steps())
                               | {i.step for i in report.warnings if i.code in REWRITE_WARNINGS and i.step})
        if needs_rewrite and max_revisions > 0:
            problems = [f"- 第 {s} 關：線索或提示缺漏，或格式不對。" for s in missing]
            problems += [f"- 第 {i.step} 關 [{i.code}]：{i.message}" for i in report.issues
                         if i.step in needs_rewrite and (i.severity == "error" or i.code in REWRITE_WARNINGS)]
            user = (f"{write_user}\n\n你上一版寫的內容：\n{json.dumps(written, ensure_ascii=False)}\n\n"
                    f"以下問題需要修正，只重寫第 {needs_rewrite} 關：\n" + "\n".join(problems))
            rewritten = session.ask_json("write_revision", system_write, user, 0.6)
            _apply_texts(rewritten, needs_rewrite, texts)
            result.write_revisions += 1
            game = build_game(scene, plan_levels, texts, meta)
            report = verify(scene, game, remote=remote)
        result.game, result.report = game, report
    except PlannerError as exc:
        result.error = str(exc)
    result.seconds = time.time() - started
    return result


def generate_baseline(scene: dict[str, Any], llm: LLM, n_levels: int = 3,
                      model_name: str | None = None, remote: bool = False) -> GenerationResult:
    """對照組：把整個場景交給模型，一次寫出完整 game.json；沒有候選工具、沒有程式回饋。"""
    result = GenerationResult(game=None, report=None, mode="baseline")
    started = time.time()
    session = _Session(llm, result)
    visible = {"scene_id": scene["scene_id"], "title": scene.get("title"), "play_area": scene.get("play_area"),
               "objects": [{k: v for k, v in o.items() if k != "confirmed"} | {"confirmed": o.get("confirmed")}
                           for o in scene["objects"]]}
    if remote:
        visible["photos"] = scene.get("photos", [])
    note = "玩家不在現場，只能看照片；答案所在的物品必須出現在某張照片的 shows 裡。\n" if remote else ""
    user = (f"請設計 {n_levels} 關。只能使用 confirmed 為 true 的物品；dynamic 為 true 的物品內容會變動，不能當答案。\n{note}"
            f"場景資料：\n{json.dumps(visible, ensure_ascii=False, indent=1)}")
    try:
        game = session.ask_json("baseline", SYSTEM_BASELINE, user, 0.7)
        game = copy.deepcopy(game)
        game["game_id"] = f"{scene['scene_id']}-baseline-{time.strftime('%Y%m%d-%H%M%S')}"
        game["scene_id"] = scene["scene_id"]
        game["generated_by"] = {"mode": "baseline", "model": model_name or getattr(llm, "model", "unknown"),
                                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "remote_ready": remote}
        result.game, result.report = game, verify(scene, game, remote=remote)
        result.first_plan_codes = [i.code for i in result.report.errors]
    except PlannerError as exc:
        result.error = str(exc)
    result.seconds = time.time() - started
    return result


# ---- 主持人退回修改 ---------------------------------------------------------
def game_to_plan(game: dict[str, Any]) -> list[dict[str, Any]]:
    """從 game.json 取回每關的計畫（物品、條件、答案欄位），讓修改時不用重新規劃已滿意的關卡。"""
    plan = []
    for lv in game["levels"]:
        ref = (lv.get("references") or [{}])[0]
        source = lv.get("answer_source") or {}
        plan.append({"object_id": ref.get("object_id"), "constraints": ref.get("constraints") or {},
                     "answer_field": source.get("field", ""), "transform": source.get("transform", "identity"),
                     "actions": lv.get("actions") or ["observe"]})
    return plan


def revise_game(scene: dict[str, Any], game: dict[str, Any], llm: LLM, feedback: dict[int, str],
                what: str = "write", style: str | None = None, remote: bool | None = None,
                model_name: str | None = None, max_revisions: int = 2) -> GenerationResult:
    """依主持人意見修改指定的關卡（Human-in-the-loop 的 Reflection）。
    what="write"：保留物品與答案，只重寫線索與提示；what="plan"：換掉這幾關的物品或答案，再寫線索。
    其他關卡原封不動；答案一樣由程式計算，修改後重新驗證。"""
    if what not in ("write", "plan"):
        raise ValueError("what 只能是 write（重寫線索）或 plan（換題）。")
    feedback = {int(s): str(t).strip() for s, t in feedback.items() if str(t).strip()}
    if not feedback:
        raise ValueError("請至少替一關寫下意見。")
    old_meta = game.get("generated_by", {})
    style = style or old_meta.get("style", "plain")
    remote = bool(old_meta.get("remote_ready")) if remote is None else remote
    result = GenerationResult(game=None, report=None, mode=f"host_{what}")
    started = time.time()
    session = _Session(llm, result)
    plan_levels = game_to_plan(game)
    n_levels = len(plan_levels)
    steps = sorted(s for s in feedback if 1 <= s <= n_levels)
    texts = {lv["step"]: {"clue": lv["clue"], "hints": list(lv["hints"])} for lv in game["levels"]}
    meta = {"game_id": f"{scene['scene_id']}-gen-{time.strftime('%Y%m%d-%H%M%S')}",
            "title": game.get("title", "RoomQuest"), "story": game.get("story", ""),
            "generated_by": dict(old_meta, model=model_name or getattr(llm, "model", old_meta.get("model", "unknown")),
                                 created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), style=style, remote_ready=remote,
                                 revised_from=game.get("game_id"), host_feedback={str(s): feedback[s] for s in steps},
                                 revision=what)}
    notes = "\n".join(f"- 第 {s} 關：{feedback[s]}" for s in steps)
    system_write = writer_system(style)
    try:
        if what == "plan":
            candidates = build_candidates(scene, remote=remote)
            context = (f"場景：{scene.get('title', scene['scene_id'])}\n遊戲範圍：{scene.get('play_area', '未指定')}\n"
                       f"遊戲主題：{old_meta.get('theme') or '不限'}\n共 {n_levels} 關。\n\n"
                       f"候選物品（由 Python 計算）：\n{json.dumps(candidates, ensure_ascii=False, indent=1)}")
            user = (f"{context}\n\n目前的計畫：\n{json.dumps({'levels': plan_levels}, ensure_ascii=False)}\n\n"
                    f"主持人看過之後，對下面幾關不滿意：\n{notes}\n"
                    f"請換掉這幾關的物品（不要再用原本的物品，也不要用其他關卡已經用的物品），"
                    f"輸出完整的 levels（共 {n_levels} 關），只修改第 {steps} 關。")
            revised = {i: lv for i, lv in enumerate(_plan_levels(session.ask_json("host_replan", SYSTEM_PLAN, user, 0.6)), 1)}
            plan_levels = [revised.get(s, plan_levels[s - 1]) if s in steps else plan_levels[s - 1]
                           for s in range(1, n_levels + 1)]
            report = verify(scene, build_game(scene, plan_levels, {}, meta), remote=remote)
            rounds = 0
            while not report.passed and rounds < max_revisions:
                failed = [s for s in (report.failed_steps() or steps) if s in steps] or steps
                user2 = (f"{user}\n\n你上一版的計畫：\n{json.dumps({'levels': plan_levels}, ensure_ascii=False)}\n\n"
                         f"{report.to_feedback()}\n只修改第 {failed} 關。")
                again = {i: lv for i, lv in enumerate(_plan_levels(session.ask_json("host_replan_revision", SYSTEM_PLAN, user2, 0.4)), 1)}
                plan_levels = [again.get(s, plan_levels[s - 1]) if s in failed else plan_levels[s - 1]
                               for s in range(1, n_levels + 1)]
                rounds += 1
                result.plan_revisions += 1
                report = verify(scene, build_game(scene, plan_levels, {}, meta), remote=remote)
            for s in steps:
                texts.pop(s, None)
        old_texts = {s: texts.get(s) for s in steps}
        write_user = (f"遊戲主題：{old_meta.get('theme') or '不限'}\n遊戲範圍：{scene.get('play_area', '未指定')}\n"
                      f"關卡計畫：\n{json.dumps(_writer_brief(scene, plan_levels, steps, style), ensure_ascii=False, indent=1)}")
        if what == "write":
            write_user += (f"\n\n上一版的文字：\n{json.dumps(old_texts, ensure_ascii=False)}\n\n"
                           f"主持人看過之後的意見（請依意見重寫這幾關的線索與 3 層提示）：\n{notes}")
        written = session.ask_json("host_write", system_write, write_user, 0.7)
        missing = _apply_texts(written, steps, texts)
        built = build_game(scene, plan_levels, texts, meta)
        report = verify(scene, built, remote=remote)
        redo = sorted(set(missing) | {s for s in report.failed_steps() if s in steps}
                      | {i.step for i in report.warnings if i.code in REWRITE_WARNINGS and i.step in steps})
        if redo:
            problems = [f"- 第 {i.step} 關 [{i.code}]：{i.message}" for i in report.issues if i.step in redo]
            problems += [f"- 第 {s} 關：線索或提示缺漏。" for s in missing]
            rewritten = session.ask_json("host_write_revision", system_write,
                                         f"{write_user}\n\n你剛寫的內容：\n{json.dumps(written, ensure_ascii=False)}\n\n"
                                         f"驗證器發現的問題，只重寫第 {redo} 關：\n" + "\n".join(problems), 0.5)
            _apply_texts(rewritten, redo, texts)
            result.write_revisions += 1
            built = build_game(scene, plan_levels, texts, meta)
            report = verify(scene, built, remote=remote)
        result.game, result.report = built, report
    except PlannerError as exc:
        result.error = str(exc)
    result.seconds = time.time() - started
    return result
