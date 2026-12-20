# RoomQuest

把真實空間照片變成可以在現場完成的解謎遊戲。核心原則：**AI 出題、程式驗題、人最後核准**。

- 課程：生成式 AI（期末專案，個人製作）
- 作者：B1228010 長庚 AI 四 李怡萱
- 設計筆記：[roomquest-project-hub](https://lyixuan0718.github.io/roomquest-project-hub/)・[roomquest-agent-wiki](https://lyixuan0718.github.io/roomquest-agent-wiki/)

## 在 Colab 開啟

| Notebook | 內容 |
|---|---|
| [01 驗證器與玩家模式](https://colab.research.google.com/github/lyixuan0718/roomquest/blob/main/notebooks/RoomQuest_01_verifier_player.ipynb) | 驗證遊戲、啟動玩家頁、下載遊玩紀錄 |
| [02 AI 出題](https://colab.research.google.com/github/lyixuan0718/roomquest/blob/main/notebooks/RoomQuest_02_ai_planner.ipynb) | AI 出題、主持人預覽與核准、比較實驗 |
| [03 照片解析與主持人頁](https://colab.research.google.com/github/lyixuan0718/roomquest/blob/main/notebooks/RoomQuest_03_photo_parser.ipynb) | 照片 → 場景資料、解析品質評估、主持人頁 |

## 目前進度

| 元件 | 狀態 | 說明 |
|---|---|---|
| scene.json / game.json 格式 | 完成 | 沿用 Agent Wiki W02，增加 `movable` 與 `references` |
| `roomquest/verifier.py` | 完成 | 規則驗證，不呼叫 AI；有測試案例 |
| `roomquest/play.py` + 玩家介面 | 完成 | Gradio；答案只留在伺服器端；記錄遊玩事件 |
| 真實教室場景 B0203 | 已驗證 | 2026-11-24 現場拍攝、主持人確認 16 個物品；2026-12-20 兩位同學實際遊玩：直述版 2 場、AI 謎語版 2 場（遠端模式；其中一場謎語版沒有系統紀錄），見 docs/plays-2026-12-20.md；現場模式尚未實測 |
| 示意場景 B305 | 示意案例 | 測試與 Colab 示範用，非真實教室 |
| 交誼廳 room-12 | 測試中 | 2026-12-15 用主持人頁從 13 張照片建立，主持人確認 22 個物品；**尚未有人實際遊玩** |
| `planner.py`（AI 出題） | 完成，已實測 | 候選工具 + 兩階段規劃 + 程式驗證回饋；12/14 用 gpt-oss-120b 實測 15 次 |
| 主持人核准 | 完成 | AI 生成的遊戲要預覽、核准後，玩家端才能載入 |
| 比較實驗 | 完成，已執行 | baseline / no_reflection / pipeline 各 5 次，見 docs/experiment-2026-12-14.md |
| `parser.py`（照片解析） | 完成，已實測 | 視覺模型產生場景草稿，物品一律未確認；12/15 解析 B0203 與交誼廳 |
| `parse_eval.py`（解析品質） | 完成 | 和主持人確認的 B0203 比較：找到幾個物品、可出題的數值讀對幾個 |
| 主持人頁 `app_host.py` | 完成 | 照片上傳／鏡頭 → AI 解析 → 表格修改確認 → 儲存 → AI 出題 → 驗證 → 核准 |

## 快速開始

```bash
pip install -r requirements.txt
python -m pytest -q                                    # 執行所有測試
python -m roomquest.verifier data/scenes/classroom-b305/scene.json data/scenes/classroom-b305/game.json
python app_player.py                                   # B0203 現場模式，http://127.0.0.1:7860
python app_player.py --remote --share                  # B0203 遠端示範模式（顯示教室照片）
python app_player.py --scene-dir data/scenes/classroom-b305   # 示意場景
python app_player.py --share                           # 產生公開連結（約一週後失效）
```

Colab：開啟 `notebooks/RoomQuest_01_verifier_player.ipynb`，從上到下執行。

## AI 出題（需要 Groq API key）

```bash
export GROQ_API_KEY=...                                  # Colab 改用 Secrets，見 notebooks/RoomQuest_02_ai_planner.ipynb
python -m roomquest.generate --theme 偵探                 # 產生到 data/scenes/classroom-b0203/generated/
python -m roomquest.generate --theme 偵探 --style riddle  # 謎語風格的線索
python app_player.py --game generated/<遊戲>.json --preview --remote   # 主持人預覽
python -m roomquest.approve data/scenes/classroom-b0203/generated/<遊戲>.json --by 李怡萱
python -m roomquest.experiment --runs 5                   # 三種出題方式比較
```

| 步驟 | 誰做 | 說明 |
|---|---|---|
| 候選物品 | Python | 已確認、不會變動、可唯一指認、有答案欄位的物品；清單不含答案數值 |
| 第一階段規劃 | AI | 選物品、條件、答案欄位；**答案由程式從場景資料計算** |
| 計畫驗證 | Python | 不通過就把錯誤碼與原因退回 AI，只改失敗的關卡；已通過的關卡強制保留（最多 2 次） |
| 第二階段寫作 | AI | 線索與 3 層提示；缺漏、驗證錯誤或線索寫出答案時退回一次 |

**輸入說明與照片提示**：玩家頁每關固定顯示程式產生的白話「要輸入什麼」；AI 出的題最後一層提示自動附上看得到目標物品的場景照片（2026-12-20 遊玩後加入）。

**線索風格**：`plain`（直述）或 `riddle`（謎語）。謎語風格用比喻、擬人或諧音描述物品，讓玩家先猜出是哪個東西；要讀或要數什麼仍要說清楚，諧音只用在線索、不影響答案。規劃時會混合「數數量」與「讀數字」兩種玩法。驗證器只檢查結構與答案，謎語好不好猜要靠主持人預覽與實際遊玩（完成率、提示使用次數）。
| 核准 | 主持人 | 預覽後執行 `roomquest.approve`；核准前會重新驗證 |

每次生成的 prompt、模型回覆與驗證結果都存在 `logs/generations/`，比較實驗存在 `logs/experiments/`。

- 每個物品的 `answer_labels` 是主持人寫的中文說明（例如「公告最後括號裡的分機號碼」），AI 只看到這些說明，不會看到英文欄位名稱。
- 遇到 Groq 限流會自動等待後重試；比較實驗預設每次間隔 20 秒，統計時把「沒跑起來」和「未通過」分開。
- 實測發現與修正紀錄：[docs/findings-2026-12-14.md](docs/findings-2026-12-14.md)、[docs/findings-2026-12-15.md](docs/findings-2026-12-15.md)（照片解析品質、交誼廳主持人預覽）
- 比較實驗結果（報告用表格與圖）：[docs/experiment-2026-12-14.md](docs/experiment-2026-12-14.md)

## 照片 → 場景（需要 Groq API key）

```bash
python -m roomquest.parser --scene-id b0203-parsed --from-scene data/scenes/classroom-b0203/scene.json
python -m roomquest.parse_eval logs/parses/<解析紀錄>.json data/scenes/classroom-b0203/scene.json
python app_host.py --share                                # 主持人頁（會顯示答案，連結只給主持人）
```

Colab：`notebooks/RoomQuest_03_photo_parser.ipynb`。

| 步驟 | 誰做 | 說明 |
|---|---|---|
| 照片解析 | 視覺模型 | 每 3 張一組；列出物品、逐字抄下的文字與數字、看不清楚需要現場確認的地方 |
| 合併 | Python | 同名同位置的物品合併；不同照片讀到不同數值時**兩個都留給主持人**，不替模型選 |
| 確認 | 主持人 | 在表格修改，並勾選「已確認」；只有已確認的物品會拿去出題 |
| 儲存 | Python | 照片轉正、去掉 EXIF（含 GPS）；記錄主持人改了哪些地方（`logs/parses/*-edits-*.json`） |
| 審題 | 主持人＋AI | 直接改字（重新驗證）、寫意見請 AI 重寫線索、寫意見請 AI 換題，或不核准；只改有意見的關卡，每個動作記在 `logs/reviews/<場景>-reviews.jsonl` |

- 解析時會把前面找到的物品名稱告訴模型，同一個東西沿用同一個名稱再合併；名稱相似的會在「待確認事項」提醒，主持人在「併入」欄填目標 id 就能合併。
- 位置描述不用左右（玩家站的方向不同會相反），改用固定物件當參照；用了左右的會在「待確認事項」提醒。
- 可以載入之前存好的解析場景繼續修改；鏡頭拍照按快門後自動加入。

- 解析草稿的物品一律 `confirmed: false`；缺少名稱或位置的物品不收，寫進待處理清單。
- 主持人頁不會覆蓋手工建立的場景（沒有 `parsed_by` 的 scene.json，例如 B0203）。
- 預設視覺模型 `groq:qwen/qwen3.8-27b`（Groq 文件 2026-12 列出的視覺模型，一次最多 3 張圖）；模型下架時改 `--vision-model`。

## 遊玩模式

| 模式 | 啟動方式 | 玩家看到什麼 | 用途 |
|---|---|---|---|
| 現場模式 | `python app_player.py` | 只有線索，要在教室裡觀察 | 正式玩法 |
| 遠端示範模式 | `python app_player.py --remote` | 線索＋教室照片 | 展演、錄影、不在現場時測試 |

遠端示範模式有兩個額外保證：

- **照片看得到才能出題**：scene.json 的 `photos[].shows` 標記每張照片看得清楚哪些物品的答案；遠端模式的遊戲若用到照片看不清楚的物品，驗證器回報 `REMOTE_NOT_VISIBLE`，玩家端拒絕載入。AI 出題時加 `--remote` 只會從這些物品選。
- **照片可以自由放大**：點縮圖後，下方檢視器可放大到 400% 並拖曳；也可以在新分頁開原圖。

**安全**：`launch(allowed_paths=...)` 只能開放 `photos/` 資料夾（用 `player_ui.media_paths()`）。開放整個場景資料夾會讓 `game.json` 的答案可從網址直接下載。

兩種模式的最後一層提示都是目標物品的局部照片（game.json 的 `hint_image`），讓玩家一定找得到。遊玩紀錄的 `mode` 欄位會區分兩種模式，分析時不要混在一起。

照片放在 `data/scenes/<場景>/photos/`：保留原始解析度（不縮圖，小字才看得清楚）、移除 EXIF；可能含個資的部分（如課程表）先模糊處理再提交。

## 資料格式

每個場景一個資料夾：`data/scenes/<scene_id>/scene.json` 與 `game.json`。

**scene.json 物品欄位**

| 欄位 | 說明 |
|---|---|
| `id`, `name`, `category`, `use[]`, `color`, `region`, `count`, `text` | 可被線索條件比對的屬性 |
| `attributes{}` | 其他可當答案的屬性，例如 `paper_count`、`cover_number` |
| `relations[]` | `{type: on/in/under/next_to, object: <id>}` |
| `touchable` | 玩家能否碰觸 |
| `movable` | 位置可能被移動（驗證器會提醒開場前確認） |
| `dynamic` | 內容會隨時間改變（時鐘、螢幕），**不能當答案** |
| `confirmed` | 主持人是否已確認；未確認的物品不能出題 |

**game.json 關卡欄位**

| 欄位 | 說明 |
|---|---|
| `clue`, `hints[1–3]` | 玩家看到的線索與分層提示 |
| `hint_image` | （選填）最後一層提示的目標局部照片，路徑相對於 game.json |
| `references[]` | 線索依序指向的物品與條件；每一個都必須在場景中**唯一** |
| `constraints` 的 `"$step1"` | 使用第 1 關答案當條件，驗證器會檢查依賴順序與數值 |
| `actions[]` | `observe` / `count` / `read`；`touch` / `open` 需物品 `touchable` |
| `answer`, `answer_type` | `number` / `choice` / `short_text` |
| `answer_source` | 答案從哪個物品的哪個欄位算出來；`transform`：`identity` / `last_digit` / `digits` |
| `final_code`, `final_code_from[]` | 最終密碼必須等於指定關卡答案依序組合 |

## 驗證器錯誤碼

錯誤（error）會擋下關卡；警告（warning）交給主持人判斷。

| 錯誤碼 | 等級 | 意思 |
|---|---|---|
| `SCHEMA_ERROR` | error | 欄位缺少、型別錯誤、提示數量不對 |
| `UNKNOWN_OBJECT` / `UNCONFIRMED_OBJECT` | error | 引用不存在或未經確認的物品 |
| `AMBIGUOUS_TARGET` | error | 條件同時符合多個物品 |
| `NO_MATCH` / `WRONG_TARGET` | error | 條件找不到物品，或指到別的物品 |
| `BAD_DEPENDENCY` | error | 使用尚未取得的答案、關卡編號不連續 |
| `DYNAMIC_ANSWER` | error | 答案來自會變動的物品 |
| `ANSWER_MISMATCH` / `ANSWER_SOURCE_INVALID` | error | 答案無法由場景資料算出 |
| `ANSWER_SOURCE_NOT_REFERENCED` | error | 線索沒有帶玩家找到答案所在的物品 |
| `UNSAFE_ACTION` | error | 動作不在白名單、碰觸不可碰或危險物品 |
| `FINAL_CODE_MISMATCH` | error | 最終密碼和各關答案組合不一致 |
| `JARGON_IN_TEXT` | error | 線索或提示出現程式用語（欄位名稱、物品 id、snake_case、「欄位」「屬性」），玩家看不懂 |
| `REMOTE_NOT_VISIBLE` | error | 只在遠端示範模式檢查：答案所在的物品在場景照片裡看不清楚 |
| `MOVABLE_OBJECT` | warning | 物品可能被移動，開場前確認 |
| `NAME_LEAK` | warning | 線索直接寫出物品名稱或類別 |
| `ANSWER_IN_CLUE` | warning／error | 線索或提示寫出答案（也包括前兩層提示寫出答案所在的完整數值，例如答案取最後一位時寫出「B0203」）；也會找中文數字與量詞（答案 2 時的「兩個」「雙」）。**數數量的關卡**是 error |
| `REPEATED_OBJECT` | error | 兩關用了同一個物品 |
| `VAGUE_HIDDEN_TARGET` | warning | 目標「不顯眼」（第一次來的人難找到或不認得），線索卻沒有用白話說出位置（出題時會退回重寫一次） |
| `CLUE_NO_LOCATION` | warning | 其他關卡的線索沒有說出目標的位置；玩家可能不認得這種東西、也不知道它通常在哪（出題時會退回重寫一次） |
| `DIRECTION_WORD` | warning | 線索或提示用了左、右；玩家站的方向不同就會相反（出題時會退回重寫一次） |
| `ANSWER_IN_NAME` | error | 數數量的關卡，物品名稱已經說出答案（數「雙聯開關」有幾個按鈕）；出題候選也會先排除 |

**限制**：唯一性只涵蓋主持人已確認的物品。照片沒拍到的相似物品、玩家對文字的不同理解，仍需要主持人在現場確認。

## 主持人確認紀錄

scene.json 的 `confirmation_log` 記錄「照片判讀」和「現場確認」不一致的地方，例如 B0203 的通風孔照片判讀為 14 條，現場確認為 16 條。這些是報告中「照片解析準確度」與「為什麼需要主持人確認」的依據。

## 遊玩紀錄

玩家端每個動作寫一行到 `logs/plays/<game_id>.jsonl`（作答、提示、完成時間）。這些是期末報告的數據來源；只放真實遊玩的紀錄，不手動補資料。
