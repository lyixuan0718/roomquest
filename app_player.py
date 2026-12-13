"""啟動 RoomQuest 玩家模式。

    python app_player.py                    # 現場模式：玩家在 B0203 教室裡玩
    python app_player.py --remote --share   # 遠端示範模式：顯示教室照片，給不在現場的人玩
    python app_player.py --scene-dir data/scenes/<場景>
    python app_player.py --game generated/<遊戲>.json --preview   # 主持人預覽 AI 生成、尚未核准的遊戲
"""

import argparse
from pathlib import Path

from roomquest.player_ui import build_player_app, media_paths

parser = argparse.ArgumentParser(description="RoomQuest 玩家模式")
parser.add_argument("--scene-dir", default="data/scenes/classroom-b0203", help="包含 scene.json 與 game.json 的資料夾")
parser.add_argument("--game", default="game.json", help="場景資料夾裡的遊戲檔（相對路徑），例如 generated/xxx.json")
parser.add_argument("--preview", action="store_true", help="主持人預覽：可開尚未核准的遊戲，不寫遊玩紀錄")
parser.add_argument("--remote", action="store_true", help="遠端示範模式：顯示教室照片代替現場觀察")
parser.add_argument("--log-dir", default="logs/plays", help="遊玩紀錄 JSONL 的存放位置")
parser.add_argument("--port", type=int, default=7860)
parser.add_argument("--share", action="store_true", help="產生 Gradio 公開連結（約一週後失效）")
args = parser.parse_args()

scene_dir = Path(args.scene_dir)
demo = build_player_app(scene_dir / "scene.json", scene_dir / args.game, args.log_dir,
                        remote=args.remote, preview=args.preview)
demo.launch(server_port=args.port, share=args.share, allowed_paths=media_paths(scene_dir / "scene.json"))
