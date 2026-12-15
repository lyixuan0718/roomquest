# AGENTS.md — RoomQuest 程式 repo 協作規則

## 專案目的
RoomQuest 的可執行程式：場景資料 → AI 出題 → Python 驗證 → 主持人核准 → 玩家遊玩。
設計說明放在 roomquest-project-hub 與 roomquest-agent-wiki，這個 repo 只放程式、資料與紀錄。

## 不能違反的規則
1. **verifier 是唯一的關卡把關點。** 任何 game.json 都必須通過 `roomquest.verifier.verify()` 才能給玩家；不得為了讓測試通過而放寬規則。
2. **玩家端不呼叫 AI，也不把答案送到瀏覽器。** `play.view()` 不得包含未解出的答案；修改介面後要跑 `tests/test_play.py`。
3. **程式不替模型補資料。** 格式或內容不合規就回報錯誤碼與原因，不自行猜測欄位。
4. **只使用主持人確認的物品**（`confirmed: true`）。`dynamic: true` 的物品不能當答案來源。
5. **紀錄必須真實。** `logs/` 只放實際執行或遊玩產生的檔案；不得捏造人數、時間、通過率。
6. **狀態誠實標示**：場景與遊戲的 `status` 只能是「示意案例」「測試中」「已驗證」；「已驗證」必須有對應的 `logs/plays/` 紀錄。

## 檔案結構
```
roomquest/normalize.py   答案正規化
roomquest/verifier.py    規則驗證與錯誤碼
roomquest/play.py        玩家端遊戲邏輯（不含介面）
roomquest/player_ui.py   Gradio 玩家介面（含主持人預覽、遠端示範模式）
roomquest/planner.py     AI 出題：候選工具、兩階段規劃、驗證回饋
roomquest/generate.py    產生遊戲的命令列入口
roomquest/approve.py     主持人核准（核准前重新驗證）
roomquest/experiment.py  三種出題方式的比較實驗
roomquest/parser.py      照片 → scene.json 草稿（視覺模型）
roomquest/parse_eval.py  解析草稿與主持人確認版本的比較
roomquest/host.py        主持人表格 ⇄ 場景、儲存場景、修改紀錄
roomquest/host_ui.py     Gradio 主持人頁
app_player.py            啟動玩家模式
app_host.py              啟動主持人頁
data/scenes/<scene_id>/  scene.json + game.json
tests/                   pytest
notebooks/               Colab 入口（課程格式，一格一格附說明）
logs/plays/              遊玩紀錄 JSONL
logs/generations/        AI 生成過程（prompt、回覆、驗證結果）
logs/experiments/        比較實驗結果
logs/parses/             照片解析紀錄、解析評估、主持人修改紀錄
logs/reviews/            主持人審題紀錄（改字、依意見重寫或換題、不核准、核准）
docs/                    實測發現與修正紀錄（事後分析，不改動原始紀錄）
```

## AI 出題的規則
- 答案數值一律由程式依 `answer_source` 從場景資料計算，不採用模型給的答案。
- 退回修改時只改失敗的關卡；已通過的關卡由程式保留原樣。
- AI 生成的遊戲 `approval` 為「待主持人核准」，玩家端拒絕載入；核准只能透過 `roomquest.approve`。
- 生成紀錄不得包含 API key；測試用假模型，不在測試裡呼叫真實 API。
- 給模型看的答案欄位一律用 `answer_labels` 的中文說明，不直接給英文欄位名稱。

## 照片解析的規則
- 解析草稿的物品一律 `confirmed: false`；只有主持人能把物品改成已確認。
- 程式不替模型選值：不同照片讀到不同數值時，兩個值都寫進 `unsure` 給主持人。
- 照片存進 repo 前一律經過 `parser.prepare_photo()`（轉正、去 EXIF）；人臉與個資仍由主持人處理。
- 主持人頁會顯示答案，`launch()` 不要開放 `allowed_paths`。

## 主持人審題的規則
- 主持人的意見只修改有意見的關卡（`planner.revise_game`）；答案仍由程式計算，修改後重新驗證，新版本另存，不覆蓋舊版。
- 主持人直接改的文字一樣要重新驗證；不核准要寫原因。所有審題動作都寫進 `logs/reviews/`。

## 新增場景
1. 建立 `data/scenes/<scene_id>/`，`scene_id` 使用小寫英文與連字號。
2. scene.json 的物品只寫實際觀察或主持人確認的內容；不確定就 `confirmed: false`。
3. 寫 game.json 後執行 `python -m roomquest.verifier <scene.json> <game.json>`，錯誤必須為 0。
4. 在 `tests/` 加入至少一個「改壞一處就會失敗」的測試。

## 新增驗證規則
- 每條規則有固定錯誤碼、中文訊息（說明原因與修改方向）與 `step`。
- 會擋下關卡的用 `error`；需要人判斷的用 `warning`。
- 同時新增測試與 README 錯誤碼表。

## 完成前檢查
```bash
python -m pytest -q
python -m roomquest.verifier data/scenes/<scene_id>/scene.json data/scenes/<scene_id>/game.json
python app_player.py --scene-dir data/scenes/<scene_id>   # 手機寬度實際玩到最終密碼
```
