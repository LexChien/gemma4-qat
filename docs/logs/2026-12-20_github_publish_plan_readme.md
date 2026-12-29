# 2026-12-20 補發 `docs/Plan/README.md` 索引（Asia/Taipei）

依據：Lex 於 2026-12-20 16:36（Asia/Taipei）回覆「推送」，同意把先前漏發的 `docs/Plan/README.md` 更新推到公開倉庫 https://github.com/LexChien/gemma4-qat 的 `main`。

## 執行者

- 檢查、複製、紀錄、commit 與 push：Gemma4-QAT（GrokBot executor）。
- 事前唯讀稽核（2026-12-20 16:29–16:32）：Gemma4-QAT（GrokBot executor），發現此檔在 2026-12-02 M14 發佈時漏掉。

## 變更

| 路徑 | 變更 | sha256 |
|---|---|---|
| `docs/Plan/README.md` | 末尾新增 4 行索引（m11、m12、m13、m14 設計報告），其餘 12 行不變 | 前 `264cafbd50c620adbaf3254098cee9e660626ded767c05c3582b99edaeceaad3` → 後 `c6cbc231ed992be7f132c73e3ca01a7c73460796248a06230fd99f1f16228644` |
| `docs/logs/2026-12-20_github_publish_plan_readme.md` | 新增本篇 | 本篇自身雜湊記於工作專案紀錄 |
| `docs/logs/README.md` | 索引新增本篇 1 行 | 前 `3e2e3859e8170b842abf974e516c50452a4289f006209a3c01da73e0136069ef` |

- 來源：工作專案 `docs/Plan/README.md`（3,086 B，修改於 2026-12-02 02:09:54），與 `board-lab/docs/Plan/README.md` 相同；原樣複製，未改任何字。
- 連結檢查：檔內引用的 33 個路徑（含 `m11/`、`m12/`、`m13/`、`m13/tools/`、`m11/tools/m11_build_hf.py`、`m12/01_trace.md`、`m14/00_board_lowmem_design.md` 及三篇 M11–M13 日誌）在公開倉庫皆已追蹤存在。
- 敏感資訊掃描：`/Users/`、`/home/`、`192.168`、`@`、email、`ghp_`、`github_pat`、`hf_`、`sk-`、`AKIA`、PRIVATE KEY、password、ALife、CSDN 皆無命中；僅有「tokens」「token」一般用語。**未做任何去識別化修改。**

## 刻意不納入

- `docs/logs/2026-11-30_license_mit.md` 及其在工作專案 `docs/logs/README.md` 的索引行：先前即只保留在工作專案，本次不上傳。
- 其他先前排除項目（權重、SBS、訓練資料、envelope 正文、LAN 同步腳本等）不變。

## 做法

- 在發佈副本 `~/Documents/AI/gemma4-qat-publish` 工作；不動 `src/gemma`、`weights/`、網站 `Gemma4-Portable`。
- 作者與提交者沿用 `c430290`／`460b57f` 的 GitHub noreply 身分；只做 fast-forward push，不 force-push、不改寫歷史。
- 前一個遠端 `main`：`460b57f64358b3110d53309f74dce6a1a36e2404`。
- 推送後以 `git ls-remote` 核對遠端 `main`，並下載 GitHub raw 的 `docs/Plan/README.md` 比對 sha256；結果記在工作專案的本篇副本。

## 推送與遠端核對（工作專案副本補記，Gemma4-QAT／GrokBot executor）

- commit：`285df9e4e4358c92b036b3506f1f3166ec760f40`（2026-12-20 16:37:43 Asia/Taipei），作者與提交者 `Lex Chien <[EMAIL]>`。
- `git push origin main:main`：`460b57f..285df9e  main -> main`，fast-forward，未 force-push。
- `git ls-remote origin refs/heads/main`：`285df9e4e4358c92b036b3506f1f3166ec760f40`，與本機 HEAD 相同。
- GitHub raw `docs/Plan/README.md` sha256 `c6cbc231ed992be7f132c73e3ca01a7c73460796248a06230fd99f1f16228644`，與發佈副本及工作專案相同。
- GitHub raw `docs/logs/2026-12-20_github_publish_plan_readme.md` sha256 `811e9fa456a14833e2c88e3d54e0a91ca7dc51d8c8aa04956c0fb535a66f6c64`（公開版），與本機發佈副本相同。
- GitHub raw `docs/logs/README.md` sha256 `b84b9ca5f4905aae96d09074e93abb46ef5e312309b1f1a9ca433223b7707aaa`，與發佈副本相同。
- 變更檔案 3 個：`docs/Plan/README.md`、`docs/logs/2026-12-20_github_publish_plan_readme.md`（新增）、`docs/logs/README.md`；共 +37 行。
- 未納入 `docs/logs/[LOCAL_ONLY_LOG]`；未動 `src/gemma`、`weights/`、`Gemma4-Portable`。
