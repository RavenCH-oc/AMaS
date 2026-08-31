# Windows 11 開發

以下步驟只適用於本機開發；不需要 systemd 或 Linux 權限。

1. 建立並啟用虛擬環境：`py -3.14 -m venv .venv`，接著執行 `.\.venv\Scripts\Activate.ps1`。
2. 安裝套件：`python -m pip install -r requirements.txt`。
3. 在專案根目錄建立 `.env`，至少設定 `DISCORD_TOKEN`、`DEEPSEEK_API_KEY`、`DASHSCOPE_API_KEY` 與 HTTPS 的 `QWEN_BASE_URL`。請勿提交這個檔案。
4. 檢查本機設定但不連線 Discord 或模型：`python scripts/validate_config.py`。
5. 執行所有單元測試：`python -m unittest discover -s tests -v`。
6. 選擇性檢查 Usage DB：`python scripts/check_usage_db.py`。
7. 若已啟用 `memory.persistence.enabled`，可檢查文字記憶 DB：`python scripts/check_memory_db.py`。

持久化文字記憶預設關閉；若啟用，僅保存正式近期 user/assistant 文字與摘要到獨立 SQLite。請將資料庫與備份視為敏感聊天資料，限制 NTFS 權限並在適用時加密。它不保存圖片、附件、Ambient Context、Reply Context、Prompt、Persona、API Key 或 Usage Ledger 資料。
7. 啟動 Bot：`python -m bot`。

日誌預設輸出至目前 console，格式為 UTC `key=value`；可用非秘密環境變數 `AMI_LOG_LEVEL=DEBUG` 調整詳細度。按 Ctrl+C 後，Bot 會先進入 DRAINING、等待既有請求的 grace period，再關閉連線與 SQLite。

本機的 `data/usage.sqlite3` 是 Usage Ledger；它不保存聊天內容。若要在更新前備份，使用 `python scripts/backup_usage_db.py --output backups/usage-YYYYMMDD.sqlite3`，而輸出檔必須尚不存在。
