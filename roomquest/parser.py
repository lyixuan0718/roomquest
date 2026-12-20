"""RoomQuest Parser：照片 → scene.json 草稿（多模態模型）。

流程：
1. 照片每 3 張一組送給視覺模型（Groq 視覺模型一次最多 3 張），請它列出看得到的物品、
   照片裡讀得到的文字與數字，以及看不清楚、需要現場確認的地方。
2. 程式合併各組結果：同名、同位置的物品合併成一個；兩張照片讀到不同數值時不替模型選，
   兩個值都留給主持人並列為「待確認」。
3. 所有物品一律 confirmed=false。主持人在現場確認、修改後才能拿去出題
   （出題只用 confirmed=true 的物品，這條規則在 planner 與 verifier 已經存在）。

程式不替模型補資料：缺少名稱或位置的物品不收，並寫進 issues。
每次呼叫的 prompt（不含圖片內容）、回覆與等待紀錄都寫進 trace，作為報告的解析品質數據。
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .planner import PlannerError, call_with_retry, parse_json_reply
from .verifier import RELATION_KEYS, VISIBILITY

VISION_MODEL = "groq:qwen/qwen3.8-27b"
MAX_IMAGES_PER_CALL = 3            # Groq 視覺模型一次最多 3 張
MAX_IMAGE_BYTES = 800_000          # base64 請求有大小上限；超過就等比例縮小
UNSURE = "?"                       # 模型看不清楚的字元

# 視覺模型呼叫介面：(system_prompt, user_text, [(檔名, data URL)], temperature) -> 回覆文字
VisionLLM = Callable[[str, str, list[tuple[str, str]], float], str]


# ---- 圖片 -----------------------------------------------------------------
def prepare_photo(src: str | Path, dst: str | Path) -> Path:
    """把照片存成可以放進 repo 的版本：依 EXIF 轉正、去掉 EXIF（含 GPS）、JPEG 品質 93、不縮圖。
    人臉、課程表、資產編號等需要模糊的部分，仍要主持人自己處理。"""
    from PIL import Image, ImageOps

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        ImageOps.exif_transpose(image).convert("RGB").save(dst, "JPEG", quality=93, subsampling=0)
    return dst


def _needs_reencode(data: bytes) -> bool:
    """不是 JPEG，或帶有旋轉資訊（手機直拍）的照片要先轉正重存，模型才會看到正確方向。"""
    if not data.startswith(b"\xff\xd8"):
        return True
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        return image.getexif().get(0x0112, 1) != 1


def encode_image(path: str | Path, max_bytes: int = MAX_IMAGE_BYTES) -> str:
    """讀照片並轉成 data URL。檔案太大就等比例縮小重存（不裁切）；同時去掉 EXIF。"""
    data = Path(path).read_bytes()
    if len(data) > max_bytes or _needs_reencode(data):
        from PIL import Image, ImageOps

        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        scale = 1.0
        while True:
            size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            buffer = io.BytesIO()
            image.resize(size, Image.LANCZOS).save(buffer, "JPEG", quality=90, subsampling=0)
            data = buffer.getvalue()
            if len(data) <= max_bytes or scale < 0.3:
                break
            scale *= 0.85 if scale < 1.0 else 0.9
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def make_groq_vision_llm(model: str = VISION_MODEL, max_tokens: int = 8192, max_retries: int = 4) -> VisionLLM:
    """用 AISuite 呼叫 Groq 視覺模型。API key 從環境變數 GROQ_API_KEY 讀取。"""
    if not os.environ.get("GROQ_API_KEY", "").strip():
        raise PlannerError("找不到環境變數 GROQ_API_KEY。Colab 請先從 Secrets 讀出 key 再設定。")
    import aisuite as ai

    client = ai.Client(provider_configs={"groq": {"timeout": 120.0, "max_retries": 0}})
    retries: list[dict] = []

    def call(system: str, user: str, images: list[tuple[str, str]], temperature: float) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        content += [{"type": "image_url", "image_url": {"url": url}} for _, url in images]
        response = call_with_retry(lambda: client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            temperature=temperature,
            max_tokens=max_tokens,
        ), max_retries=max_retries, log=retries)
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise PlannerError("視覺模型沒有回傳文字；可能是輸出上限太小或服務暫時異常。")
        return text.strip()

    call.model = model  # type: ignore[attr-defined]
    call.retries = retries  # type: ignore[attr-defined]
    return call


# ---- 提示詞 ---------------------------------------------------------------
SYSTEM_PARSE = """你是 RoomQuest 的場景盤點員。RoomQuest 是在真實空間進行的解謎遊戲：玩家讀線索、到現場找到物品，讀出或數出上面的數字。
請根據照片列出「固定在現場、玩家看得到」的物品，特別是上面有可讀文字、數字、型號、編號，或可以數的特徵（孔、格子、按鈕）的物品。

規則：
1. 只列照片裡真的看得到的東西，不要推測照片外的物品。
2. 文字逐字抄寫；看不清楚的字元用 ? 代替，絕對不要猜數字。數量也一樣：數不清楚就在 unsure 寫明「需現場確認」。
   同樣的東西有好幾個、排在一起（例如一排三盞吊燈、牆上三個控制面板）時，列成一個物品，count 寫總數；
   數數量也是一種好玩的關卡，所以可以數的東西一定要寫 count（數量只寫在 count，不要再放進 readings）。
   螢幕上會變的數字（溫度、時間、水溫、電量）不要放進 readings。
3. readings 是玩家可能被要求讀出或數出的值：key 用簡短英文 snake_case（例如 extension、model、room、label、vertical_vents），
   label 用中文說明這個值在物品上的什麼地方（例如「公告最後括號裡的分機號碼」），讓沒看過照片的人也知道要讀哪裡。
4. region 用房間裡固定、看得到的物件當參照描述位置（例如「黑板上方」「前門外」「講桌上」「吧台和洗手台之間」「天花板」）。
   不要用左、右、前、後：照片從哪裡拍、玩家站在哪裡，左右就不同。上方、下方、旁邊、之間、靠近某物可以用。
5. use 寫物品的用途（例如「提醒擦桌椅」「標示教室」）。
6. movable：小東西、可以被拿走的（滑鼠、粉筆盒）為 true。dynamic：整個物品的內容都會變（黑板上的字、課程表、電視螢幕、日曆）才是 true；
   只有螢幕會變、機身上的編號或品牌固定的（例如飲水機、冷氣面板），dynamic 為 false，螢幕上的數字不要放進 readings。
7. relations 只在同一組照片裡清楚看得到時填，type 只能是 on、in、under、next_to，object_name 寫另一個物品的 name。
8. 不要記錄人臉、姓名、學號、手機號碼等個人資料；遇到就略過，並在 unsure 註明。
9. seen_in 寫這個物品出現在哪幾張照片（用題目給的檔名）。
   visibility 寫「第一次來、叫不出這東西名字、也不知道它通常放哪裡的人」能不能找到它並看清要讀或要數的地方：
   「明顯」（一眼就看到、人人都認得，例如門牌、黑板、整個箱子）、「普通」（認得出來但要走近看，例如公告上的字）、
   「不顯眼」（小、顏色和背景相近、很多人不認得或不會注意，或要放大才看得清楚，例如牆上的小面板、天花板角落的設備）。
10. 只輸出一個 JSON 物件，不要其他文字。

輸出格式：
{"objects": [{"name": "粉紅色公告", "category": "公告", "color": "粉紅色", "region": "黑板右上角", "count": 1,
  "use": ["提醒擦桌椅"], "text": "照片中可讀的文字",
  "readings": [{"key": "extension", "value": "5036", "label": "公告最後括號裡的分機號碼"}],
  "relations": [{"type": "on", "object_name": "黑板"}],
  "movable": false, "dynamic": false, "visibility": "普通", "seen_in": ["03_board.jpg"],
  "unsure": "看不清楚、需要現場確認的地方，沒有就留空"}]}"""


def _user_prompt(batch: list[tuple[str, str]], context: str, known: list[dict[str, Any]] | None = None) -> str:
    lines = [f"空間說明：{context or '（主持人沒有填寫）'}", "這一組照片（依序對應附上的圖片）："]
    lines += [f"{i}. {name}：{caption or '（無說明）'}" for i, (name, caption) in enumerate(batch, start=1)]
    if known:
        # 同一個空間拍了很多角度：把前面找到的物品告訴模型，同一個東西沿用同一個名稱，程式才能合併
        lines += ["", "前面幾組照片已經找到下列物品。如果這組照片裡看到的是同一個東西，name 與 region 請用完全相同的寫法；"
                  "只有新的物品才取新名字："]
        lines += [f"- {o['name']}（{o['region']}）" for o in known[:60]]
    return "\n".join(lines)


# ---- 解析結果 --------------------------------------------------------------
@dataclass
class ParseResult:
    scene: dict[str, Any]
    issues: list[str]
    trace: list[dict[str, Any]] = field(default_factory=list)
    model: str = VISION_MODEL
    created: str = ""

    def summary(self) -> dict[str, Any]:
        objects = self.scene["objects"]
        return {
            "scene_id": self.scene["scene_id"], "model": self.model, "created": self.created,
            "photos": len(self.scene["photos"]), "api_calls": len(self.trace),
            "objects": len(objects), "objects_with_readings": sum(1 for o in objects if o["attributes"]),
            "unsure_items": sum(1 for o in objects if o.get("unsure")), "issues": len(self.issues),
            "rate_limit_waits": sum(len(c.get("rate_limit_waits") or []) for c in self.trace),
        }

    def save(self, log_dir: str | Path) -> Path:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = log_dir / f"{self.scene['scene_id']}-parse-{stamp}.json"
        payload = {"summary": self.summary(), "issues": self.issues, "scene_draft": self.scene, "trace": self.trace}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path


def _norm_name(text: str) -> str:
    return re.sub(r"[\s　、，,。.（）()「」\"'·-]", "", str(text)).lower()


def _clean_value(value: Any) -> Any:
    """數字保留為整數；其他轉成去頭尾空白的字串。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and float(value).is_integer():
        return int(value)
    text = str(value).strip()
    return int(text) if re.fullmatch(r"[1-9]\d{0,2}|0", text) else text


def _clean_object(raw: Any, batch_files: list[str], index: int, issues: list[str]) -> dict[str, Any] | None:
    """檢查一個模型回傳的物品。缺少必要欄位就不收（不替模型補）。"""
    where = f"第 {index} 個物品（照片 {', '.join(batch_files)}）"
    if not isinstance(raw, dict):
        issues.append(f"{where}格式不是物件，已略過。")
        return None
    name, region = raw.get("name"), raw.get("region")
    if not isinstance(name, str) or not name.strip():
        issues.append(f"{where}缺少名稱，已略過。")
        return None
    if not isinstance(region, str) or not region.strip():
        issues.append(f"「{name}」缺少位置（region），已略過；請主持人手動新增。")
        return None

    readings, labels, unsure = {}, {}, []
    count_reading = None
    for reading in raw.get("readings") or []:
        if not isinstance(reading, dict) or not re.fullmatch(r"[a-z][a-z0-9_]*", str(reading.get("key", ""))):
            issues.append(f"「{name}」有一筆讀數的 key 不合格式，已略過：{reading!r}"[:160])
            continue
        if reading.get("value") in (None, ""):
            continue
        key, value = reading["key"], _clean_value(reading["value"])
        if key == "count":  # 數量只放在 count 欄位；同一個數量存兩份，主持人改了一份另一份就會錯
            if isinstance(value, int) and value > 0:
                count_reading = value
            continue
        readings[key] = value
        if isinstance(reading.get("label"), str) and reading["label"].strip():
            labels[f"attributes.{key}"] = reading["label"].strip()
        if UNSURE in str(value):
            unsure.append(f"{key} 有看不清楚的字元：{value}")

    seen = [f for f in (raw.get("seen_in") or []) if f in batch_files] or list(batch_files)
    relations = [{"type": r["type"], "object_name": str(r["object_name"]).strip()}
                 for r in raw.get("relations") or []
                 if isinstance(r, dict) and r.get("type") in RELATION_KEYS and r.get("object_name")]
    if isinstance(raw.get("unsure"), str) and raw["unsure"].strip():
        unsure.insert(0, raw["unsure"].strip())
    count = raw.get("count")
    count = count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else None
    if count_reading is not None:
        if count in (None, 1):
            count = count_reading
        elif count != count_reading:
            unsure.append(f"數量讀到兩個不同的值：{count} / {count_reading}，需現場確認")
    return {
        "name": name.strip(),
        "category": str(raw.get("category") or "").strip() or name.strip(),
        "use": [str(u).strip() for u in raw.get("use") or [] if str(u).strip()],
        "color": str(raw.get("color") or "").strip(),
        "region": region.strip(),
        "count": count or 1,
        "text": str(raw["text"]).strip() if isinstance(raw.get("text"), str) and raw["text"].strip() else None,
        "attributes": readings,
        "answer_labels": labels,
        "_relations": relations,
        "touchable": False,
        "movable": bool(raw.get("movable", False)),
        "dynamic": bool(raw.get("dynamic", False)),
        **({"visibility": raw["visibility"]} if raw.get("visibility") in VISIBILITY else {}),
        "confirmed": False,
        "seen_in": seen,
        "unsure": unsure,
    }


def _same_object(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """同名就視為同一個物品（模型已被要求同一個東西沿用同一個名稱）；名稱相似的另外標給主持人。"""
    return _norm_name(a["name"]) == _norm_name(b["name"])


def _similar(a: str, b: str) -> bool:
    x, y = set(_norm_name(a)), set(_norm_name(b))
    return bool(x and y) and len(x & y) / len(x | y) >= 0.5


def _merge_into(base: dict[str, Any], other: dict[str, Any]) -> None:
    """同一個物品出現在兩組照片：合併來源照片與讀數；數值不同時兩個都留給主持人確認。"""
    base["seen_in"] += [f for f in other["seen_in"] if f not in base["seen_in"]]
    if other["count"] != base["count"] and max(other["count"], base["count"]) > 1:
        base["unsure"].append(f"不同照片數到的數量不同：{base['count']} / {other['count']}，需現場確認")
        base["count"] = max(base["count"], other["count"])
    if _norm_name(other["region"]) != _norm_name(base["region"]) and other["region"] not in base.get("_regions", []):
        base.setdefault("_regions", []).append(other["region"])
    for key, value in other["attributes"].items():
        if key not in base["attributes"]:
            base["attributes"][key] = value
        elif str(base["attributes"][key]) != str(value):
            base["unsure"].append(f"{key} 在不同照片讀到不同的值：{base['attributes'][key]} / {value}，需現場確認")
    for path, label in other["answer_labels"].items():
        base["answer_labels"].setdefault(path, label)
    if not base["text"] and other["text"]:
        base["text"] = other["text"]
    base["use"] += [u for u in other["use"] if u not in base["use"]]
    base["_relations"] += [r for r in other["_relations"] if r not in base["_relations"]]
    base["unsure"] += [u for u in other["unsure"] if u not in base["unsure"]]


def merge_objects(found: list[dict[str, Any]], issues: list[str]) -> list[dict[str, Any]]:
    """合併各組照片的結果、編上 obj_01…，並把 relations 的名稱換成 id。"""
    merged: list[dict[str, Any]] = []
    for obj in found:
        match = next((m for m in merged if _same_object(m, obj)), None)
        if match:
            _merge_into(match, obj)
        else:
            merged.append(obj)
    for index, obj in enumerate(merged, start=1):
        obj["id"] = f"obj_{index:02d}"
    for obj in merged:
        others = [o for o in merged if o is not obj and o["category"] == obj["category"] and _similar(o["name"], obj["name"])]
        for other in others:
            obj["unsure"].append(f"可能和 {other['id']}「{other['name']}」是同一個；是的話在「併入」欄填 {other['id']}")
        if obj.pop("_regions", None):
            obj["unsure"].append("不同照片寫的位置不一樣，請確認位置描述")
        if re.search(r"[左右]", obj["region"]):
            obj["unsure"].append("位置用了左右；建議改成靠近哪個固定物件（玩家站的方向不同，左右會相反）")
    by_name = {}
    for obj in merged:
        by_name.setdefault(_norm_name(obj["name"]), []).append(obj["id"])
    for obj in merged:
        relations = []
        for rel in obj.pop("_relations"):
            ids = by_name.get(_norm_name(rel["object_name"]), [])
            if len(ids) == 1 and ids[0] != obj["id"]:
                relations.append({"type": rel["type"], "object": ids[0]})
            else:
                issues.append(f"「{obj['name']}」的關係 {rel['type']} → 「{rel['object_name']}」找不到唯一對應的物品，已略過。")
        obj["relations"] = relations
        if not obj["answer_labels"]:
            del obj["answer_labels"]
        if not obj["unsure"]:
            del obj["unsure"]
        if obj["text"] is None:
            del obj["text"]
    ordered = ["id", "name", "category", "use", "color", "region", "count", "text", "attributes", "answer_labels",
               "relations", "touchable", "movable", "dynamic", "visibility", "confirmed", "seen_in", "unsure"]
    return [{k: o[k] for k in ordered if k in o} for o in merged]


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def parse_photos(photos: list[str | Path], llm: VisionLLM, scene_id: str, title: str = "",
                 captions: dict[str, str] | None = None, context: str = "",
                 batch_size: int = MAX_IMAGES_PER_CALL, model_name: str | None = None,
                 sleep: Callable[[float], None] = time.sleep, pause: float = 0.0) -> ParseResult:
    """照片 → scene.json 草稿。photos 是照片路徑；captions 以檔名對應主持人寫的簡短說明。"""
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", scene_id):
        raise ValueError("scene_id 只能用小寫英文、數字與連字號，例如 lab-e1-305。")
    if not photos:
        raise ValueError("至少需要一張照片。")
    paths = [Path(p) for p in photos]
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("照片檔名重複，請先改名。")
    captions = captions or {}
    batch_size = max(1, min(batch_size, MAX_IMAGES_PER_CALL))
    issues: list[str] = []
    trace: list[dict[str, Any]] = []
    found: list[dict[str, Any]] = []
    retries = getattr(llm, "retries", None)

    queue = [paths[i:i + batch_size] for i in range(0, len(paths), batch_size)]
    while queue:
        batch_paths = queue.pop(0)
        batch = [(p.name, captions.get(p.name, "")) for p in batch_paths]
        user = _user_prompt(batch, context, [{"name": o["name"], "region": o["region"]} for o in found])
        images = [(p.name, encode_image(p)) for p in batch_paths]
        before = len(retries) if isinstance(retries, list) else 0
        began = time.time()
        entry: dict[str, Any] = {"stage": "parse", "photos": [n for n, _ in batch], "user": user,
                                 "image_bytes": [len(url) for _, url in images]}
        try:
            reply = llm(SYSTEM_PARSE, user, images, 0.1)
            entry["reply"] = reply
            data = parse_json_reply(_strip_thinking(reply))
            raw_objects = data.get("objects")
            if not isinstance(raw_objects, list):
                raise PlannerError("回覆裡沒有 objects 陣列。")
        except PlannerError as exc:
            entry["error"] = str(exc)
            raw_objects = []
            if len(batch_paths) > 1:
                # 一次多張可能超過輸出額度（Groq 免費額度每分鐘輸出 token 有上限）：改成一張一張重試
                entry["split_into_single_photos"] = True
                queue = [[p] for p in batch_paths] + queue
            else:
                issues.append(f"照片 {batch[0][0]} 解析失敗：{exc}；這張照片的物品請主持人手動新增。")
        entry["seconds"] = round(time.time() - began, 1)
        entry["rate_limit_waits"] = retries[before:] if isinstance(retries, list) else []
        entry["objects_returned"] = len(raw_objects)
        trace.append(entry)
        batch_files = [n for n, _ in batch]
        for index, raw in enumerate(raw_objects, start=1):
            obj = _clean_object(raw, batch_files, index, issues)
            if obj:
                found.append(obj)
        if pause and queue:
            sleep(pause)

    objects = merge_objects(found, issues)
    photo_entries = []
    for path in paths:
        shows = [o["id"] for o in objects if path.name in o["seen_in"] and o["attributes"]]
        photo_entries.append({"file": f"photos/{path.name}", "caption": captions.get(path.name, ""), "shows": shows})
    created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    model = model_name or getattr(llm, "model", VISION_MODEL)
    scene = {
        "scene_id": scene_id,
        "title": title or scene_id,
        "status": "測試中",
        "source": f"照片解析草稿（{model}，{created}）；所有物品尚未經主持人確認",
        "play_area": context,
        "photos": photo_entries,
        "objects": objects,
        "confirmation_log": [],
        "parsed_by": {"model": model, "created": created, "photos": len(paths)},
    }
    return ParseResult(scene=scene, issues=issues, trace=trace, model=model, created=created)


# ---- 命令列 -----------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    import argparse

    from .verifier import load_json

    ap = argparse.ArgumentParser(description="照片 → scene.json 草稿（需要 GROQ_API_KEY）")
    ap.add_argument("--scene-id", required=True, help="小寫英文與連字號，例如 b0203-parsed")
    ap.add_argument("--photos", nargs="*", default=[], help="照片檔案或資料夾")
    ap.add_argument("--from-scene", default=None,
                    help="改用某個 scene.json 列出的照片與照片說明（評估解析品質用，例如 B0203）")
    ap.add_argument("--title", default="")
    ap.add_argument("--context", default="", help="空間說明，例如「教室前半部：黑板牆、講桌、前門外」")
    ap.add_argument("--model", default=VISION_MODEL)
    ap.add_argument("--pause", type=float, default=5.0, help="每次呼叫之間暫停秒數（免費額度限流）")
    ap.add_argument("--log-dir", default="logs/parses")
    args = ap.parse_args(argv)

    captions: dict[str, str] = {}
    paths: list[Path] = []
    context = args.context
    if args.from_scene:
        source = Path(args.from_scene)
        scene = load_json(source)
        for photo in scene.get("photos", []):
            path = source.parent / photo["file"]
            paths.append(path)
            captions[path.name] = photo.get("caption", "")
        context = context or scene.get("play_area", "")
    for item in args.photos:
        item = Path(item)
        if item.is_dir():
            paths += sorted(p for p in item.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        else:
            paths.append(item)
    try:
        llm = make_groq_vision_llm(args.model)
        result = parse_photos(paths, llm, args.scene_id, args.title, captions, context,
                              model_name=args.model, pause=args.pause)
    except (PlannerError, ValueError) as exc:
        print(exc)
        return 2
    log_path = result.save(args.log_dir)
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))
    for issue in result.issues:
        print("•", issue)
    print(f"解析紀錄：{log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
