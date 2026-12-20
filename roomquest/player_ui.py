"""Gradio 玩家介面。答案只存在伺服器端；瀏覽器只收到目前要顯示的文字與照片。"""

from __future__ import annotations

import html
from pathlib import Path
from urllib.parse import quote

import gradio as gr

from .play import PlayLogger, load_approved_game, load_scene_photos, new_state, reveal_hint, submit, view


def _render(game: dict, state: dict, feedback: str = ""):
    v = view(game, state)
    collected = "、".join(v["collected"]) if v["collected"] else "（還沒有）"
    if v["phase"] == "level":
        progress = f"**第 {v['step']} / {v['total']} 關**｜已取得：{collected}"
        clue = f"### 線索\n\n{v['clue']}"
        if v.get("input_hint"):
            clue += f"\n\n> **要輸入：** {v['input_hint']}"
    elif v["phase"] == "final":
        progress = f"**最後一步**｜已取得：{collected}"
        clue = f"### 最終密碼\n\n{v['clue']}"
    else:
        minutes, seconds = divmod(v["elapsed"], 60)
        progress = "**挑戰完成**"
        clue = (f"## 你解開了「{v['title']}」\n\n最終密碼：**{game['final_code']}**\n\n"
                f"用時 {minutes} 分 {seconds} 秒｜打開提示 {v['hint_total']} 次｜答錯 {v['wrong_total']} 次")
    hints = "\n".join(f"{i}. {h}" for i, h in enumerate(v["hints"], start=1))
    hints_md = f"**提示**\n\n{hints}" if hints else ""
    playing = v["phase"] in ("level", "final")
    if not v["hints_left"]:
        hint_label = "沒有更多提示了"
    elif v["next_hint_is_image"]:
        hint_label = "最後提示：顯示目標照片"
    else:
        hint_label = f"顯示下一層提示（剩 {v['hints_left']} 層）"
    return (
        state,
        progress,
        clue,
        hints_md,
        feedback,
        gr.update(value="", visible=playing, label="最終密碼" if v["phase"] == "final" else "你的答案"),
        gr.update(visible=playing),
        gr.update(visible=v["phase"] == "level", interactive=v["hints_left"] > 0, value=hint_label),
        gr.update(value=v["hint_image"], visible=v["hint_image"] is not None),
    )


def media_paths(scene_path: str | Path) -> list[str]:
    """launch(allowed_paths=...) 只能開放照片資料夾。
    開放整個場景資料夾會讓 game.json（含答案）可以從網址直接下載。"""
    return [str((Path(scene_path).resolve().parent / "photos"))]


def photo_viewer_html(photos: list[tuple[str, str]], index: int, zoom: int) -> str:
    """可自由放大、拖曳的照片檢視器。圖片用原始解析度，由 Gradio 的檔案路徑提供。"""
    if not photos:
        return ""
    index = max(0, min(int(index or 0), len(photos) - 1))
    path, caption = photos[index]
    url = "/gradio_api/file=" + quote(path)
    zoom = max(100, min(int(zoom or 100), 400))
    return (
        f'<div class="rq-viewer" style="overflow:auto;max-height:75vh;border:1px solid #d0d0d0;border-radius:8px;'
        f'-webkit-overflow-scrolling:touch;background:#f6f6f6">'
        f'<img src="{url}" alt="{html.escape(caption)}" '
        f'style="width:{zoom}%;max-width:none;height:auto;display:block"></div>'
        f'<p style="margin-top:6px;font-size:0.9em">{html.escape(caption)}｜放大後用捲軸或觸控板拖曳畫面｜'
        f'<a href="{url}" target="_blank" rel="noopener">在新分頁開啟原圖</a>（可用瀏覽器自由縮放）</p>'
    )


def build_player_app(scene_path: str | Path, game_path: str | Path,
                     log_dir: str | Path | None = "logs/plays", remote: bool = False,
                     preview: bool = False) -> gr.Blocks:
    """preview=True 是主持人預覽：可以開尚未核准的遊戲，紀錄不寫入玩家資料夾。"""
    # 未通過驗證、或（非預覽時）尚未核准的遊戲會在這裡被拒絕
    game = load_approved_game(scene_path, game_path, allow_unapproved=preview, remote=remote)
    if preview:
        log_dir = None
    photos = load_scene_photos(scene_path) if remote else []
    mode = "remote" if remote else "onsite"
    logger = PlayLogger(Path(log_dir) if log_dir else None)

    def start():
        state = new_state(mode)
        logger.write(game, state, "start")
        return _render(game, state)

    def on_submit(state, text):
        state, message, _ = submit(game, state, text, logger)
        return _render(game, state, message)

    def on_hint(state):
        return _render(game, reveal_hint(game, state, logger))

    with gr.Blocks(title=f"RoomQuest｜{game['title']}") as demo:
        gr.Markdown(f"# {game['title']}\n\n{game.get('story', '')}")
        if preview:
            gr.Markdown(f"> **主持人預覽**：核准狀態為「{game.get('approval', '已核准')}」。"
                        "預覽不會寫入遊玩紀錄；確認沒問題後再核准，才能給玩家。")
        if remote:
            gr.Markdown("> **遠端示範模式**：你不在現場，請用下面的教室照片代替現場觀察。"
                        "實際遊戲時，玩家要在教室裡找答案，畫面不會有這些照片。")
            with gr.Accordion("教室照片（點一張照片，下方會放大顯示）", open=True):
                gallery = gr.Gallery(value=photos, columns=3, height="auto", object_fit="contain",
                                     show_label=False, allow_preview=False)
                with gr.Row():
                    photo_pick = gr.Dropdown(choices=[(cap or f"照片 {i + 1}", i) for i, (_, cap) in enumerate(photos)],
                                             value=0, label="檢視哪一張", scale=3)
                    zoom = gr.Slider(100, 400, value=100, step=25, label="放大倍率（%）", scale=2)
                viewer = gr.HTML(photo_viewer_html(photos, 0, 100))

            def pick_from_gallery(evt: gr.SelectData):
                return gr.update(value=evt.index)

            gallery.select(pick_from_gallery, outputs=photo_pick)
            photo_pick.change(lambda i, z: photo_viewer_html(photos, i, z), inputs=[photo_pick, zoom], outputs=viewer)
            zoom.change(lambda i, z: photo_viewer_html(photos, i, z), inputs=[photo_pick, zoom], outputs=viewer)
        state = gr.State()
        progress = gr.Markdown()
        clue = gr.Markdown()
        answer = gr.Textbox(label="你的答案", placeholder="輸入數字或短詞，按 Enter 送出")
        with gr.Row():
            submit_btn = gr.Button("確認答案", variant="primary")
            hint_btn = gr.Button("顯示下一層提示")
        feedback = gr.Markdown()
        hints = gr.Markdown()
        hint_image = gr.Image(label="最後提示：目標物品", visible=False, interactive=False)
        restart_btn = gr.Button("重新開始", size="sm")
        gr.Markdown("<small>玩家模式只讀取主持人核准、且通過 Python 驗證的遊戲資料；遊玩時不呼叫 AI。</small>")

        outputs = [state, progress, clue, hints, feedback, answer, submit_btn, hint_btn, hint_image]
        demo.load(start, outputs=outputs)
        submit_btn.click(on_submit, inputs=[state, answer], outputs=outputs)
        answer.submit(on_submit, inputs=[state, answer], outputs=outputs)
        hint_btn.click(on_hint, inputs=[state], outputs=outputs)
        restart_btn.click(start, outputs=outputs)
    return demo
