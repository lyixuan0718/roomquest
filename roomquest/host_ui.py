"""Gradio 主持人頁：照片 → AI 解析 → 主持人修改確認 → 儲存場景 → AI 出題 → 驗證 → 核准。

這一頁會顯示答案，只給主持人用，不要把連結給玩家。
模型由 vision_llm_factory / text_llm_factory 建立，測試時可換成假模型。
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import gradio as gr

from .approve import approve
from .generate import run_once, save_outputs
from .host import (COLUMNS, DATATYPES, LEVEL_COLUMNS, SceneExists, apply_text_edits, feedback_from_rows,
                   game_to_rows, log_review, rows_to_scene, save_scene, scene_to_rows)
from .parser import VISION_MODEL, make_groq_vision_llm, parse_photos, prepare_photo
from .planner import DEFAULT_MODEL, PlannerError, build_candidates, make_groq_llm, revise_game
from .verifier import verify

HOST_NOTE = ("**主持人專用**：這一頁會顯示答案，不要把連結給玩家。"
             "照片會轉正並去掉 EXIF（含 GPS）；人臉、課程表、資產編號等請先自行模糊或不要上傳。")


def _safe_name(name: str, taken: set[str]) -> str:
    stem = re.sub(r"[^0-9A-Za-z_-]+", "_", Path(name).stem).strip("_") or "photo"
    candidate, n = f"{stem}.jpg", 2
    while candidate in taken:
        candidate, n = f"{stem}_{n}.jpg", n + 1
    return candidate


def add_photos(files: list[Any] | None, photos: list[str], work_dir: str) -> list[str]:
    """收進照片：一律轉正、去 EXIF、存成 .jpg，檔名不重複。"""
    photos = list(photos or [])
    taken = {Path(p).name for p in photos}
    for item in files or []:
        src = item if isinstance(item, str) else getattr(item, "name", None) or getattr(item, "path", None)
        if not src:
            continue
        name = _safe_name(Path(src).name, taken)
        taken.add(name)
        photos.append(str(prepare_photo(src, Path(work_dir) / name)))
    return photos


def _caption_rows(photos: list[str], old: Any) -> list[list[str]]:
    previous = {}
    for row in _rows(old):
        if row and row[0]:
            previous[str(row[0])] = str(row[1] or "") if len(row) > 1 else ""
    return [[Path(p).name, previous.get(Path(p).name, "")] for p in photos]


def _rows(value: Any) -> list[list[Any]]:
    """gr.Dataframe 可能回傳 pandas DataFrame 或 list。"""
    if value is None:
        return []
    if hasattr(value, "values") and hasattr(value, "columns"):
        return value.values.tolist()
    if isinstance(value, dict) and "data" in value:
        return value["data"]
    return list(value)


def _warn(message: str, outputs: int):
    """提示問題但不動其他元件：用 gr.Error 會讓輸出元件變成錯誤狀態，表格就看不到了。最後一個輸出是狀態文字。"""
    gr.Warning(message)
    return tuple([gr.update()] * (outputs - 1) + [f"⚠ {message}"])


def _scene_choices(scenes_root: Path) -> list[str]:
    return sorted(p.parent.name for p in Path(scenes_root).glob("*/scene.json"))


def _is_parsed(scenes_root: Path, choice: str) -> bool:
    try:
        return "parsed_by" in json.loads((Path(scenes_root) / choice / "scene.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def _report_md(report) -> str:
    if report is None:
        return ""
    lines = [f"**{'✓ 通過' if report.passed else '✗ 不通過'}**（錯誤 {len(report.errors)}、警告 {len(report.warnings)}）"]
    lines += [f"- ✗ `{i.code}` {i.message}" for i in report.errors]
    lines += [f"- △ `{i.code}` {i.message}" for i in report.warnings]
    return "\n".join(lines)


def build_host_app(scenes_root: str | Path = "data/scenes", log_root: str | Path = "logs",
                   vision_llm_factory: Callable[[], Any] | None = None,
                   text_llm_factory: Callable[[], Any] | None = None,
                   vision_model: str = VISION_MODEL, text_model: str = DEFAULT_MODEL) -> gr.Blocks:
    scenes_root, log_root = Path(scenes_root), Path(log_root)
    vision_llm_factory = vision_llm_factory or (lambda: make_groq_vision_llm(vision_model))
    text_llm_factory = text_llm_factory or (lambda: make_groq_llm(text_model))
    work_dir = tempfile.mkdtemp(prefix="roomquest-host-")

    with gr.Blocks(title="RoomQuest 主持人") as demo:
        gr.Markdown("# RoomQuest 主持人\n\n照片 → AI 解析 → 主持人確認 → AI 出題 → 程式驗證 → 核准")
        gr.Markdown(HOST_NOTE)
        photos_state = gr.State([])
        draft_state = gr.State(None)
        scene_path_state = gr.State("")
        game_path_state = gr.State("")

        gr.Markdown("## 1. 照片")
        with gr.Row():
            scene_id = gr.Textbox(label="場景 id（必填；小寫英文、數字、連字號）", placeholder="lounge-12f")
            title = gr.Textbox(label="場景名稱（選填）", placeholder="蘊德樓 12 樓交誼廳")
        context = gr.Textbox(label="空間說明（選填）：遊戲範圍與大致配置",
                             placeholder="整間交誼廳：落地窗、吧台、中間大桌、雙開門")
        with gr.Row():
            upload = gr.File(label="上傳照片（必填，可多選）", file_count="multiple", file_types=["image"])
            camera = gr.Image(label="或用鏡頭拍照（按快門後自動加入，可以連續拍）", sources=["webcam"], type="filepath")
        gallery = gr.Gallery(label="已加入的照片", columns=6, height=180, allow_preview=True)
        captions = gr.Dataframe(headers=["檔名", "說明（拍到哪裡，可留空）"], datatype=["str", "str"],
                                interactive=True, label="照片說明", wrap=True)
        clear = gr.Button("清除全部照片", size="sm")

        gr.Markdown("## 2. AI 解析照片")
        parse_btn = gr.Button("AI 解析照片", variant="primary")
        reload = gr.Dropdown(label="或載入已經存好的照片解析場景，繼續修改（手工建立的場景不能在這裡改）",
                             choices=[c for c in _scene_choices(scenes_root) if _is_parsed(scenes_root, c)],
                             value=None, interactive=True)
        parse_status = gr.Markdown()
        table = gr.Dataframe(headers=COLUMNS, datatype=DATATYPES, interactive=True, wrap=True,
                             label="場景物品（可直接修改；在現場確認過的物品勾「已確認」，只有已確認的物品會拿去出題）")
        gr.Markdown("可讀數值與數值說明的格式：`key=值；key2=值2`，例如 `extension=5036` 與 "
                    "`extension=公告最後括號裡的分機號碼`。要新增物品就在最下面一列填寫；要刪除就把整列清空。")

        gr.Markdown("## 3. 儲存場景")
        save_btn = gr.Button("儲存場景", variant="primary")
        save_status = gr.Markdown()

        gr.Markdown("## 4. AI 出題與驗證")
        existing = gr.Dropdown(label="或直接用已經存好的場景", choices=_scene_choices(scenes_root), value=None,
                               interactive=True)
        with gr.Row():
            theme = gr.Textbox(label="遊戲主題", value="偵探")
            style = gr.Radio([("謎語（比喻、擬人、諧音）", "riddle"), ("直述", "plain")], value="riddle",
                             label="線索風格")
            remote = gr.Checkbox(label="遠端示範模式（只用照片看得清楚的物品）", value=False)
        gen_btn = gr.Button("AI 出題", variant="primary")
        gen_status = gr.Markdown()

        gr.Markdown("## 5. 主持人審題\n\n"
                    "表格含答案，只給主持人看。**雙擊格子就能輸入**，打完按 Enter。不滿意的地方有三種處理方式：\n"
                    "- **直接改字**：改線索或提示的文字，按「儲存我改的文字」，會重新驗證。\n"
                    "- **請 AI 重寫**：在「主持人意見」寫下哪裡不對（例如「通風口是方的，不是圓的」），按「依意見重寫線索」。物品和答案不變。\n"
                    "- **換題**：物品或答案本身不好（例如名稱已經說出數量），寫下意見後按「依意見換題」。\n\n"
                    "只有你寫了意見的關卡會被修改，其他關卡保持原樣。每次修改都會記錄下來。")
        game_pick = gr.Dropdown(label="或載入這個場景之前出過的題（關掉頁面、出錯後可以從這裡接著審）",
                                choices=[], value=None, interactive=True)
        levels = gr.Dataframe(headers=LEVEL_COLUMNS, datatype=["number", "str", "str", "str", "str", "str", "str", "str"],
                              column_widths=["5%", "17%", "22%", "13%", "13%", "13%", "6%", "11%"],
                              interactive=True, wrap=True, label="關卡內容")
        with gr.Row():
            save_text_btn = gr.Button("儲存我改的文字")
            rewrite_btn = gr.Button("依意見重寫線索（AI）")
            replan_btn = gr.Button("依意見換題（AI）")
        review_status = gr.Markdown()

        gr.Markdown("## 6. 核准或不核准")
        approver = gr.Textbox(label="主持人姓名（必填）")
        with gr.Row():
            approve_btn = gr.Button("核准這個遊戲", variant="primary")
            reject_btn = gr.Button("不核准（記下表格裡的意見）", variant="stop")
        approve_status = gr.Markdown()

        # ---- 事件 ----
        def on_upload(files, photos, old_captions):
            photos = add_photos(files, photos, work_dir)
            return photos, photos, _caption_rows(photos, old_captions), None

        def on_camera(image, photos, old_captions):
            if not image:
                return photos, photos, _caption_rows(photos, old_captions), None
            named = Path(work_dir) / f"camera_{len(photos) + 1:02d}{Path(image).suffix or '.png'}"
            shutil.copy(image, named)
            photos = add_photos([str(named)], photos, work_dir)
            return photos, photos, _caption_rows(photos, old_captions), None

        def on_clear():
            return [], [], [], None

        upload.upload(on_upload, [upload, photos_state, captions], [photos_state, gallery, captions, upload])
        camera.change(on_camera, [camera, photos_state, captions], [photos_state, gallery, captions, camera])
        clear.click(on_clear, None, [photos_state, gallery, captions, upload])

        def on_parse(photos, sid, ttl, ctx, caption_rows):
            sid = (sid or "").strip()
            if not sid:
                return _warn("請先在第 1 步填「場景 id」（必填），例如 lounge-12f。", 3)
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", sid):
                return _warn("場景 id 只能用小寫英文、數字與連字號，例如 lounge-12f。", 3)
            if not photos:
                return _warn("請先在第 1 步上傳照片，或用鏡頭拍照。", 3)
            gr.Info(f"開始解析 {len(photos)} 張照片；免費額度有限流，每 3 張大約要 1 分鐘，請稍候。")
            cap = {str(r[0]): str(r[1] or "") for r in _rows(caption_rows) if r and r[0]}
            try:
                llm = vision_llm_factory()
                result = parse_photos(photos, llm, (sid or "").strip(), ttl, cap, ctx, pause=3.0)
            except (PlannerError, ValueError) as exc:
                return None, [], f"✗ {exc}"
            log_path = result.save(log_root / "parses")
            s = result.summary()
            lines = [f"解析完成：{s['photos']} 張照片、{s['api_calls']} 次呼叫，找到 **{s['objects']}** 個物品"
                     f"（{s['objects_with_readings']} 個有可讀數值、{s['unsure_items']} 個需要現場確認）。"
                     f"所有物品都還沒確認。紀錄：`{log_path}`"]
            lines += [f"- {i}" for i in result.issues]
            return result.scene, scene_to_rows(result.scene), "\n".join(lines)

        def on_reload(choice):
            if not choice:
                return gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            scene = json.loads((Path(scenes_root) / choice / "scene.json").read_text(encoding="utf-8"))
            confirmed = sum(1 for o in scene["objects"] if o.get("confirmed"))
            note = (f"已載入 `{choice}`：{len(scene['objects'])} 個物品，已確認 {confirmed} 個。"
                    "修改後按「儲存場景」；這次的修改也會記錄下來。")
            return scene, scene_to_rows(scene), note, [], choice, scene.get("title", "")

        reload.change(on_reload, reload, [draft_state, table, parse_status, photos_state, scene_id, title])

        parse_btn.click(on_parse, [photos_state, scene_id, title, context, captions],
                        [draft_state, table, parse_status])

        def on_save(rows, draft, photos):
            if not draft:
                return "", "請先解析照片。"
            scene, errors = rows_to_scene(_rows(rows), draft)
            if errors:
                return "", "✗ 表格有問題，還沒有儲存：\n" + "\n".join(f"- {e}" for e in errors)
            try:
                path, report, edits = save_scene(scene, photos, scenes_root, draft, log_root / "parses")
            except SceneExists as exc:
                return "", f"✗ {exc}"
            confirmed = sum(1 for o in scene["objects"] if o["confirmed"])
            candidates = build_candidates(scene)
            lines = [f"已儲存 `{path}`：{len(scene['objects'])} 個物品，已確認 {confirmed} 個；"
                     f"可出題的物品 {len(candidates)} 個（需要至少 3 個才能出三關）。",
                     f"主持人修改紀錄：`{edits}`", _report_md(report)]
            if confirmed == 0:
                lines.append("提醒：還沒有任何物品被確認，AI 不會用它們出題。")
            return str(path), "\n\n".join(lines)

        save_btn.click(on_save, [table, draft_state, photos_state], [scene_path_state, save_status])

        def _load(path):
            return json.loads(Path(path).read_text(encoding="utf-8"))

        def _scene_of(game_path):
            return Path(game_path).parent.parent / "scene.json"

        def _show(game_path, report, head):
            game, scene = _load(game_path), _load(_scene_of(game_path))
            text = "\n\n".join([f"{head}　遊戲 `{game_path}`，最終密碼 **{game['final_code']}**。",
                                  _report_md(report), "請在現場（或用照片）確認每一關只會指到一個物品，再核准。"])
            return game_to_rows(game, scene), text

        def _games_of(scene_path):
            folder = Path(scene_path).parent / "generated" if scene_path else None
            return sorted((p.name for p in folder.glob("*.json")), reverse=True) if folder and folder.exists() else []

        def on_existing(choice):
            path = str(Path(scenes_root) / choice / "scene.json") if choice else ""
            return path, gr.update(choices=_games_of(path), value=None)

        existing.change(on_existing, existing, [scene_path_state, game_pick])

        def on_pick(name, scene_path):
            if not name or not scene_path:
                return gr.update(), gr.update(), gr.update()
            game_path = Path(scene_path).parent / "generated" / name
            game, scene = _load(game_path), _load(scene_path)
            report = verify(scene, game, remote=bool(game.get("generated_by", {}).get("remote_ready")))
            rows, text = _show(game_path, report, f"已載入（目前狀態：{game.get('approval', '未標示')}）。")
            return str(game_path), rows, text

        game_pick.change(on_pick, [game_pick, scene_path_state], [game_path_state, levels, review_status])

        def on_generate(scene_path, thm, stl, rmt):
            if not scene_path:
                return _warn("請先儲存場景（第 3 步），或在上方選一個已經存好的場景。", 4)
            scene_dir = Path(scene_path).parent
            scene = _load(scene_path)
            if len(build_candidates(scene, remote=rmt)) < 3:
                return _warn("可出題的物品少於 3 個：請確認更多物品，並替它們填上可讀數值與說明，或數量大於 1。", 4)
            try:
                result = run_once(scene, text_llm_factory(), "pipeline", 3, thm or None, text_model, remote=rmt,
                                  style=stl or "riddle")
            except PlannerError as exc:
                return _warn(str(exc), 4)
            game_path, trace = save_outputs(result, scene_dir, log_root / "generations")
            if game_path is None:
                return gr.update(), gr.update(), gr.update(), f"✗ 沒有產生遊戲：{result.error}（紀錄 `{trace}`）"
            rows, text = _show(game_path, result.report, "AI 出題完成。")
            return (str(game_path), rows, gr.update(choices=_games_of(scene_path), value=None),
                    text + f"\n\n生成紀錄：`{trace}`\n\n往下到第 5 步審題。")

        gen_btn.click(on_generate, [scene_path_state, theme, style, remote],
                      [game_path_state, levels, game_pick, gen_status])

        def on_save_text(game_path, rows):
            if not game_path:
                return _warn("請先按「AI 出題」，或從上方選單載入之前出過的題。", 3)
            game, changes = apply_text_edits(_load(game_path), _rows(rows))
            if not changes:
                return _warn("沒有偵測到文字修改：雙擊線索或提示的格子修改，按 Enter 後再按這個按鈕。", 3)
            scene = _load(_scene_of(game_path))
            report = verify(scene, game, remote=bool(game.get("generated_by", {}).get("remote_ready")))
            game["approval"] = "待主持人核准"
            Path(game_path).write_text(json.dumps(game, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            log_review(log_root / "reviews", scene["scene_id"], {"action": "edit_text", "game_id": game["game_id"],
                       "changes": changes, "errors": [i.code for i in report.errors]})
            rows2, text = _show(game_path, report, f"已儲存 {len(changes)} 處文字修改並重新驗證。")
            return game_path, rows2, text

        save_text_btn.click(on_save_text, [game_path_state, levels], [game_path_state, levels, review_status])

        def _revise(game_path, rows, what):
            if not game_path:
                return _warn("請先按「AI 出題」，或從上方選單載入之前出過的題。", 4)
            feedback = feedback_from_rows(_rows(rows))
            if not feedback:
                return _warn("請先在表格第 2 欄「主持人意見」寫下哪一關哪裡不對（雙擊格子輸入，按 Enter），再按這個按鈕。", 4)
            game, scene = _load(game_path), _load(_scene_of(game_path))
            try:
                result = revise_game(scene, game, text_llm_factory(), feedback, what=what, model_name=text_model)
            except (PlannerError, ValueError) as exc:
                return _warn(str(exc), 4)
            new_path, trace = save_outputs(result, _scene_of(game_path).parent, log_root / "generations")
            log_review(log_root / "reviews", scene["scene_id"], {
                "action": f"ai_{what}", "game_id": game["game_id"], "new_game_id": (result.game or {}).get("game_id"),
                "feedback": {str(k): v for k, v in feedback.items()}, "passed": result.passed,
                "errors": [i.code for i in result.report.errors] if result.report else [], "error": result.error})
            if new_path is None:
                return game_path, gr.update(), gr.update(), f"✗ 修改失敗，表格保持原樣：{result.error}（紀錄 `{trace}`）"
            label = "依意見重寫了" if what == "write" else "依意見換掉了"
            rows2, text = _show(new_path, result.report, f"{label}第 {sorted(feedback)} 關（舊版保留在同一個資料夾）。")
            picks = gr.update(choices=sorted((p.name for p in Path(new_path).parent.glob("*.json")), reverse=True),
                              value=None)
            return str(new_path), rows2, picks, text

        rewrite_btn.click(lambda g, r: _revise(g, r, "write"), [game_path_state, levels],
                          [game_path_state, levels, game_pick, review_status])
        replan_btn.click(lambda g, r: _revise(g, r, "plan"), [game_path_state, levels],
                         [game_path_state, levels, game_pick, review_status])

        def on_approve(game_path, name, rows):
            if not game_path:
                return _warn("請先按「AI 出題」，或從上方選單載入之前出過的題。", 1)[0]
            if not (name or "").strip():
                return _warn("請填主持人姓名。", 1)[0]
            if apply_text_edits(_load(game_path), _rows(rows))[1]:
                return _warn("表格裡有還沒儲存的文字修改：請先按「儲存我改的文字」。", 1)[0]
            try:
                game = approve(game_path, name.strip())
            except ValueError as exc:
                return f"✗ {exc}"
            log_review(log_root / "reviews", game["scene_id"], {"action": "approve", "game_id": game["game_id"],
                       "by": name.strip()})
            scene_dir = Path(game_path).parent.parent
            rel = Path(game_path).relative_to(scene_dir)
            return (f"已核准「{game['title']}」。玩家模式：\n\n"
                    f"```\npython app_player.py --scene-dir {scene_dir} --game {rel}\n```")

        approve_btn.click(on_approve, [game_path_state, approver, levels], approve_status)

        def on_reject(game_path, name, rows):
            if not game_path:
                return _warn("請先按「AI 出題」，或從上方選單載入之前出過的題。", 1)[0]
            feedback = feedback_from_rows(_rows(rows))
            if not feedback:
                return _warn("請在表格第 2 欄「主持人意見」寫下不核准的原因（雙擊格子輸入，按 Enter）。", 1)[0]
            game = _load(game_path)
            game["approval"] = "主持人退回"
            game["review_feedback"] = {str(k): v for k, v in feedback.items()}
            Path(game_path).write_text(json.dumps(game, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            log_review(log_root / "reviews", game["scene_id"], {"action": "reject", "game_id": game["game_id"],
                       "by": (name or "").strip(), "feedback": game["review_feedback"]})
            return ("已記錄為「主持人退回」，原因寫進遊戲檔與審題紀錄。可以用「依意見重寫線索」或「依意見換題」產生新版本。")

        reject_btn.click(on_reject, [game_path_state, approver, levels], approve_status)

    return demo
