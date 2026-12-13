# StockCouncil — 多 Agent 台股投資決策系統

依照 [計畫書](PLAN.md) 開發的多 Agent 台股分析系統。目前完成 **Phase 1（資料管線）、Phase 2（分析師 Agent）、Phase 3（多 Agent 協作）、Phase 4（回測）、Phase 5（模擬交易）**。

## 每天怎麼用（新手先看這裡）

完整說明在 [新手使用手冊](docs/BEGINNER_GUIDE.md)：第一次設定、每天兩個指令、訊號卡片怎麼看、回測報告怎麼看、風險說明。

```bash
python main.py fetch --all   # 晚上更新資料
python main.py report        # 看今天的報告：【有參考買點】決定明天要不要掛限價單
```

訊號只對下一個交易日有效；開盤落在參考買進區間內才買；停損看收盤，跌破就隔天開盤賣，不保證成交價；「歷史頻率」不是勝率。

## 快速開始

```bash
# 1. 安裝依賴
pip install -r requirements.txt

# 2. 設定 LLM 與金鑰
# 預設用本機 Claude Code 的訂閱（Pro/Max），不需 API 金鑰：
#   安裝 Claude Code 後執行一次 `claude` 登入即可
# 想改用 Anthropic API：把 config.yaml 的 llm.backend 改成 api，並在 .env 填 ANTHROPIC_API_KEY
copy .env.example .env
# FINMIND_TOKEN 可選，免費申請可提高速率上限

# 3. 抓資料（Phase 1 驗收）
python main.py fetch 2330        # 台積電 2 年日K + 財報 + 籌碼 → SQLite
python main.py package 2330      # 檢視完整分析資料包（指標已算好）

# 4. 技術面分析（Phase 2 驗收，需 Claude 訂閱登入或 API key）
python main.py analyze 2330
python main.py analyze --all     # 分析 config.yaml watchlist 的 5 檔股票

# 5. 完整多 Agent 決策流程（Phase 3 驗收）
python main.py council 2330      # 四分析師平行 → 預測 → 多空辯論 → 經理 → 風控
python main.py council --all

# 6. 歷史回測（Phase 4）
python main.py backtest 2330 --strategy rule              # 均線基準策略，免 API 費，逐日決策
python main.py backtest 2330 --strategy llm --months 6    # LLM 技術面策略，每週決策一次（抽樣控制成本）
python main.py backtest-signals                           # 每日訊號回測：樣本內外分開，和 0050 含息比較（免 LLM）

# 7. 模擬交易（Phase 5）
python main.py paper run 2330    # 單檔：更新資料 → council → 虛擬下單 → Telegram 推播
python main.py paper run --all   # 整個 watchlist（5 檔 ≈ 50 次 LLM 呼叫/天）
python main.py paper status     # 模擬帳戶現況

# 8. 每日訊號報告（新手主要看這個）
python main.py report            # 訊號 + 回測提醒 + 白話理由（AI 一天一次；失敗或寫錯自動改用程式模板）
python main.py report --no-llm   # 不呼叫 AI
python main.py report --send     # 另外推播摘要到 Telegram（不含持股明細）

# 9. 網頁介面

streamlit run dashboard/app.py
# 側欄「每日訊號報告」：和 CLI、Telegram 同一份內容與提醒
# 🔍 個股分析：輸入任意台股代號 → K線圖 + AI 評分卡 + 操作建議（進場/目標/停損）+ 短期方向預測
#    「快速技術分析」約 30 秒（1 次 LLM 呼叫）；「完整 AI 決策」約 3-4 分鐘（四分析師+辯論+風控）
# 另有：模擬帳戶 / 決策鏈（含辯論全文）/ Agent 報告
```

一次 council 約 10 次 LLM 呼叫（4 分析師 + 預測 + 辯論 4 發言 + 經理），辯論回合數可在 `config.yaml` 的 `debate.rounds` 調整。

## 專案結構

```
StockCouncil/
├── main.py                     # CLI 入口
├── config.yaml                 # 股票池、模型分工、風控參數
├── stock_agents/
│   ├── config.py               # 設定載入
│   ├── data/
│   │   ├── finmind.py          # FinMind API 抓取（日K/月營收/財報/法人/融資券/PER/新聞）
│   │   ├── indicators.py       # MA/RSI/KD/MACD/量能（純 pandas）
│   │   └── pipeline.py         # 抓取 → 存 DB → 組技術/基本/籌碼分析資料包
│   ├── db/database.py          # SQLite 儲存 + agent_reports / decisions 決策紀錄
│   ├── agents/
│   │   ├── schema.py           # 共用輸出 Schema（評分/信心度/理由）
│   │   ├── base.py             # 共用 LLM 呼叫（structured output + DB 記錄）
│   │   ├── technical.py        # 技術面分析師
│   │   ├── fundamental.py      # 基本面分析師（營收/EPS/估值）
│   │   ├── chips.py            # 籌碼面分析師（法人/融資券）
│   │   ├── sentiment.py        # 新聞情緒分析師（Haiku 省成本）
│   │   ├── predictor.py        # 預測 Agent（綜合四份報告）
│   │   ├── debate.py           # 多空辯論（Bull vs Bear 攻防）
│   │   ├── portfolio_manager.py # 投資組合經理（最終裁決）
│   │   └── risk.py             # 風控（否決權，純程式公式：部位=風險金額÷停損距離）
│   ├── graph/council.py        # 協作流程 DAG（分析師平行 → 預測 → 辯論 → 經理 → 風控）
│   ├── backtest/
│   │   ├── engine.py           # 逐日重放引擎（t 日收盤決策、t+1 開盤成交、手續費+證交稅、停損停利）
│   │   ├── strategies.py       # rule 均線基準（免費）/ LLM 技術面策略（週頻抽樣）
│   │   └── metrics.py          # 年化報酬、最大回撤、勝率、Sharpe、vs 加權報酬指數
│   ├── execution/paper_trading.py  # 模擬交易（虛擬帳戶/持倉/停損管理，SQLite 持久化）
│   └── notify/telegram.py      # Telegram 推播（未設定則略過）
├── dashboard/app.py            # Streamlit 儀表板
└── data/stock.db               # SQLite（自動建立，git ignore）
```

## 每日排程（Windows 工作排程器）

每天晚上自動抓資料、產生報告並推播摘要（建議；路徑換成你的專案資料夾）：

```powershell
schtasks /Create /TN "StockCouncil-Report" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 19:00 `
  /TR "cmd /c cd /d C:\你的路徑\StockCouncil && python main.py fetch --all && python main.py report --send >> data\report.log 2>&1"
```

盤後（FinMind 法人資料約 17:00 後齊全）自動跑模擬交易：

```powershell
# 以系統管理員 PowerShell 執行一次即可（每個交易日 17:30 觸發）
schtasks /Create /TN "StockCouncil-Paper" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 17:30 `
  /TR "cmd /c cd /d c:\Users\lubob\Desktop\StockCouncil && python main.py paper run --all >> data\paper.log 2>&1"
```

移除排程：`schtasks /Delete /TN "StockCouncil-Paper" /F`

## 回測防 look-ahead bias 的措施

- 決策函式只收到決策日（含）以前的資料切片；所有指標為 backward-looking（rolling/EWM）
- 月營收套用 40 天公告延遲才可見；三大法人為每日盤後公布，可用到當日
- 買進以隔日開盤價成交（開盤偏離建議價 +2% 則放棄）；停損/停利以每日高低價檢查，同日雙觸以停損優先
- 免費層 FinMind 無還原股價（贊助會員限定），現金股利除息日會有小幅失真；大盤基準用免費的加權報酬指數（含息）

訊號回測（`backtest-signals`，計畫 §4.4）另外做到：

- 第 t 日收盤出訊號、最早 t+1 開盤成交；開盤要落在買進區間內才成交；一價漲跌停無法成交
- 停損是收盤確認：收盤跌破停損，隔天開盤出場（和每日卡片、持股警戒同一個規則）；停利是盤中碰到賣出區間下緣就賣
- 策略與 0050 用同一套虛擬資金規則（100 萬、最多 5 檔、整股、扣手續費與證交稅、期末扣出場成本），現金股利記成現金
- 配股、分割（例如 0050 在 2025-06-18 一拆四）調整股數，零股折現，策略的停損停利同步換算；開盤跳超過 15% 卻沒有公司行動紀錄時標「無法公平比較」
- 除權息資料依「權／息」類型分開：純配股不產生現金，「權息」混合或格式不明的列會列進無法比較的原因，不會被靜默略過
- 停牌不假設能用最後收盤價賣掉；停牌超過 `max_suspend_days`（預設 20 個交易日）時標「無法公平比較」
- 前 2/3 樣本內、後 1/3 樣本外各自從頭算，報告開頭放樣本外；沒有配息資料時標「無法公平比較」
- 「歷史頻率」是有買點的訊號 20 個交易日後上漲的比例，不是勝率；樣本少於 30 次不顯示
- 沒設定歷史成分名單（`universe.membership_file`）時，結果標成「探索性」，開頭固定寫「探索性結果，不判定策略是否勝過 0050」；只有能公平比較、非探索性、有 0050 結果時才寫贏或沒贏
- 兩個防偷看測試：插入未來的法人資料、改動未來的 K 線，過去的訊號與交易都不能變

## 核心設計原則

**LLM 負責推理，數字計算交給程式。** 所有技術指標由 pandas 算好再餵給 Claude 解讀；輸出用 `messages.parse()` + Pydantic 強制結構化 JSON（評分 -100~+100、信心度、進場/停損/停利價位），並全部記錄到 `agent_reports` 表以便追溯「為什麼買」。

## 開發進度

- [x] Phase 1：資料管線（FinMind → SQLite → 指標計算）
- [x] Phase 2：技術面分析師 Agent MVP + 共用 Schema
- [x] Phase 3：多 Agent 協作（基本面/籌碼/情緒 → 預測 → 多空辯論 → 經理 → 風控否決權）
- [x] Phase 4：回測引擎（rule 基準 + LLM 抽樣策略、防 look-ahead bias、vs 大盤指標）
- [x] Phase 5：模擬交易（虛擬帳戶）+ Telegram 推播 + Streamlit 儀表板 + 每日排程
- [ ] Phase 6：Shioaji 真實下單（保留人工確認）

## 測試

測試全部用離線假資料，不需要網路、FinMind token 或 API 金鑰：

```bash
pip install -r requirements-dev.txt
python -m pytest
```

每次開 PR 時 GitHub Actions 會自動跑同一套測試（`.github/workflows/ci.yml`）。

## 免責聲明

本系統為個人研究用途，LLM 不是預測機器，不保證獲利。實際投資盈虧自負。

## 作者與著作權

本專案由 **盧信廷（Lu Bob，GitHub [@luboblu](https://github.com/luboblu)）** 設計與開發。

© 2026 盧信廷 Lu Bob. All rights reserved.

本專案之程式碼、系統設計與文件，著作權及其他智慧財產權均屬作者所有，受中華民國著作權法及相關法律保護。未經作者書面同意，不得重製、改作、散布、公開傳輸或作商業使用。詳見 [LICENSE](LICENSE)。

本專案引用之第三方資料、套件與素材，權利屬原權利人所有，依其授權條款使用。
