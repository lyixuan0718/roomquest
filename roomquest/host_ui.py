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
from .host import COLUMNS, DATATYPES, SceneExists, rows_to_scene, save_scene, scene_to_rows
from .parser import VISION_MODEL, make_groq_vision_llm, parse_photos, prepare_photo
from .planner import DEFAULT_MODEL, PlannerError, build_candidates, make_groq_llm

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
            scene_id = gr.Textbox(label="場景 id（小寫英文、數字、連字號）", placeholder="lab-e1-305")
            title = gr.Textbox(label="場景名稱", placeholder="E1-305 實驗室")
        context = gr.Textbox(label="空間說明：遊戲範圍與大致配置", placeholder="實驗室前半部：白板牆、講桌、前門外")
        with gr.Row():
            upload = gr.File(label="上傳照片（可多選）", file_count="multiple", file_types=["image"])
            camera = gr.Image(label="或用鏡頭拍一張", sources=["webcam"], type="filepath")
        add_camera = gr.Button("加入鏡頭拍的照片")
        gallery = gr.Gallery(label="已加入的照片", columns=6, height=180, allow_preview=True)
        captions = gr.Dataframe(headers=["檔名", "說明（拍到哪裡，可留空）"], datatype=["str", "str"],
                                interactive=True, label="照片說明", wrap=True)
        clear = gr.Button("清除全部照片", size="sm")

        gr.Markdown("## 2. AI 解析照片")
        parse_btn = gr.Button("AI 解析照片", variant="primary")
        parse_status = gr.Markdown()
        table = gr.Dataframe(headers=COLUMNS, datatype=DATATYPES, interactive=True, wrap=True,
                             label="場景物品（可直接修改；在現場確認過的物品勾「已確認」，只有已確認的物品會拿去出題）")
        gr.Markdown("可讀數值與數值說明的格式：`key=值；key2=值2`，例如 `extension=5036` 與 "
                    "`extension=公告最後括號裡的分機號碼`。要新增物品就在最下面一列填寫；要刪除就把整列清空。")

        gr.Markdown("## 3. 儲存場景")
        save_btn = gr.Button("儲存場景", variant="primary")
        save_status = gr.Markdown()

        gr.Markdown("## 4. AI 出題與驗證")
        with gr.Row():
            theme = gr.Textbox(label="遊戲主題", value="偵探")
            style = gr.Radio([("謎語（比喻、擬人、諧音）", "riddle"), ("直述", "plain")], value="riddle",
                             label="線索風格")
            remote = gr.Checkbox(label="遠端示範模式（只用照片看得清楚的物品）", value=False)
        gen_btn = gr.Button("AI 出題", variant="primary")
        gen_status = gr.Markdown()
        levels = gr.Dataframe(headers=["關", "線索", "答案", "物品", "提示"], interactive=False, wrap=True,
                              label="關卡內容（含答案，只給主持人看）")

        gr.Markdown("## 5. 核准")
        approver = gr.Textbox(label="核准者姓名")
        approve_btn = gr.Button("核准這個遊戲")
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
        add_camera.click(on_camera, [camera, photos_state, captions], [photos_state, gallery, captions, camera])
        clear.click(on_clear, None, [photos_state, gallery, captions, upload])

        def on_parse(photos, sid, ttl, ctx, caption_rows):
            if not photos:
                return None, [], "請先加入照片。"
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

        def on_generate(scene_path, thm, stl, rmt):
            if not scene_path:
                return "", [], "請先儲存場景。"
            scene_dir = Path(scene_path).parent
            scene = json.loads(Path(scene_path).read_text(encoding="utf-8"))
            if len(build_candidates(scene, remote=rmt)) < 3:
                return "", [], "✗ 可出題的物品少於 3 個：請確認更多物品，並替它們填上可讀數值與說明。"
            try:
                result = run_once(scene, text_llm_factory(), "pipeline", 3, thm or None, text_model, remote=rmt,
                                  style=stl or "riddle")
            except PlannerError as exc:
                return "", [], f"✗ {exc}"
            game_path, trace = save_outputs(result, scene_dir, log_root / "generations")
            rows = [[lv["step"], lv["clue"], lv["answer"], lv["references"][0]["object_id"], " / ".join(lv["hints"])]
                    for lv in (result.game or {}).get("levels", [])]
            head = (f"遊戲 `{game_path}`，最終密碼 **{result.game['final_code']}**。" if result.game else "沒有產生遊戲。")
            text = "\n\n".join([head, _report_md(result.report), f"生成紀錄：`{trace}`",
                                "請在現場（或用照片）確認每一關只會指到一個物品，再核准。"])
            return str(game_path or ""), rows, text

        gen_btn.click(on_generate, [scene_path_state, theme, style, remote], [game_path_state, levels, gen_status])

        def on_approve(game_path, name):
            if not game_path:
                return "請先產生遊戲。"
            if not (name or "").strip():
                return "請填核准者姓名。"
            try:
                game = approve(game_path, name.strip())
            except ValueError as exc:
                return f"✗ {exc}"
            scene_dir = Path(game_path).parent.parent
            rel = Path(game_path).relative_to(scene_dir)
            return (f"已核准「{game['title']}」。玩家模式：\n\n"
                    f"```\npython app_player.py --scene-dir {scene_dir} --game {rel}\n```")

        approve_btn.click(on_approve, [game_path_state, approver], approve_status)

    return demo
