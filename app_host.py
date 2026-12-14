"""啟動 RoomQuest 主持人頁（需要 GROQ_API_KEY）。

    python app_host.py            # 本機
    python app_host.py --share    # Colab：產生公開連結（只給主持人，這一頁會顯示答案）
"""

import argparse

from roomquest.host_ui import build_host_app
from roomquest.parser import VISION_MODEL
from roomquest.planner import DEFAULT_MODEL

parser = argparse.ArgumentParser(description="RoomQuest 主持人頁")
parser.add_argument("--scenes-root", default="data/scenes")
parser.add_argument("--log-root", default="logs")
parser.add_argument("--vision-model", default=VISION_MODEL)
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--port", type=int, default=7861)
parser.add_argument("--share", action="store_true")
args = parser.parse_args()

demo = build_host_app(args.scenes_root, args.log_root, vision_model=args.vision_model, text_model=args.model)
demo.launch(server_port=args.port, share=args.share)
