# 2026-12-28 公開更新：Gemma4-Neo M18-A（Asia/Taipei）

依據：Lex 於 2026-12-28 21:02（Asia/Taipei）回覆「Commit push」，同意把本地專案近期改動（大型檔案除外）推到公開倉庫 https://github.com/LexChien/gemma4-qat 的 `main`。

## 執行者

- 稽核、複製、去識別化、掃描、commit、push、遠端核對與本篇紀錄：Gemma4-QAT（GrokBot executor）。

## 稽核結果

- 發佈副本 `~/Documents/AI/gemma4-qat-publish`：工作區乾淨，`main` 與 `origin/main` 同在 `47e47a4`（2026-12-26 16:55:17，M16.1）。M15–M16（`d2d45ed`）與 M16.1（`47e47a4`）先前已發佈。
- 上次發佈（`47e47a4`，2026-12-26 16:55）之後，工作專案只有 M18-A 的新檔：`src/g4qat/eval/neo_bench120.py`（21:32）、`out/neo/m18_eval/`（21:36–22:33）、`docs/logs/2026-12-26_M18A_bench120.md` 與 `docs/logs/README.md`（22:34）。2026-12-27 與 12-28 沒有任何檔案變動。
- 逐檔比對發佈副本已追蹤的 1,133 個檔案與工作專案：上次發佈後修改過的檔案，差異只有先前的去識別化（本機絕對路徑改為 `~/…`、`file://` 本機連結改為相對路徑）與 2026-12-20 發佈日誌在工作專案的補記，沒有新內容。
- M18-A 數字核對：日誌中的分數與 `out/neo/m18_eval/summary_*.json` 及四份 jsonl 逐筆計數一致（`neo_a_m16_1_e1` Plain 104/120、Envelope 91/120；`clean_master` Plain 107/120、Envelope 94/120），六份評測檔 sha256 與日誌第 3 節所列相同。

## 第一次提交

- commit：`2ba653aab5896f1cba40cba199b0c5401e11a15b`（2026-12-28 21:05:25 Asia/Taipei），作者與提交者 `Lex Chien <LexChien@users.noreply.github.com>`。
- `git push origin main`：`47e47a4..2ba653a  main -> main`，fast-forward，未 force-push、未使用 `--no-verify`。
- 9 個檔案，+877／−0：

| 路徑 | 變更 | sha256 |
|---|---|---|
| `src/g4qat/eval/neo_bench120.py` | 新增，M18-A 120 題評測工具（原樣複製） | `edc67adee6bb11fe436a5af9159bc92b5e1cd7a3adedde86b3a69476654b7fd5` |
| `docs/logs/2026-12-26_M18A_bench120.md` | 新增，M18-A 基準驗收日誌（去識別化 1 處） | `9a7b4fdedf96b428f69cf912900ac4949973e23de51922b856525460bae7bf66` |
| `docs/logs/README.md` | 索引末尾新增 M18-A 1 行 | `e6f7f7e26e09a183ecc3ee152347c567a8a467147a680ac7ac731a483efb05fd` |
| `docs/Plan/m18/raw/m18_eval/plain_neo_a_m16_1_e1.jsonl` | 新增，逐題答案（原樣複製） | `4acf4102097679231113522eba48fc4a60743d05200b7865245593d3f950c335` |
| `docs/Plan/m18/raw/m18_eval/env_neo_a_m16_1_e1.jsonl` | 新增，逐題答案（原樣複製） | `064ffb7d6c9e94397dcd5156dd8aa2e9bb8faaf9abb7534522a844d46d0a4203` |
| `docs/Plan/m18/raw/m18_eval/plain_clean_master.jsonl` | 新增，逐題答案（原樣複製） | `1957562ec57881c83ad506e6825cd4099e44b3ba354e28dd0941186a27a7e46a` |
| `docs/Plan/m18/raw/m18_eval/env_clean_master.jsonl` | 新增，逐題答案（原樣複製） | `dd745d60d36d9223d8a0b58ce09c62190e54b47497e2b19ac25ffec45c85eb8d` |
| `docs/Plan/m18/raw/m18_eval/summary_neo_a_m16_1_e1.json` | 新增，分數摘要（原樣複製） | `e40d963675f665473504857ed51bb77653dc6e41e8593fe9c3fce33bd87c01ea` |
| `docs/Plan/m18/raw/m18_eval/summary_clean_master.json` | 新增，分數摘要（原樣複製） | `0301aff1ce5be1a2cf7e230de9e64ebece16fa5d4b8b206b3ce5a30cb7a63792` |

- 評測紀錄原本在工作專案 `out/neo/m18_eval/`（`out/` 不發佈），依 M14 把板端評測答案放在 `docs/Plan/m14/raw/board_eval/` 的做法，複製到 `docs/Plan/m18/raw/m18_eval/`。四份 jsonl 只含題號、模型答案、評分與耗時，不含題目或 envelope 正文（單筆答案最長 169 字元）。

## 刻意不納入

- 大型檔案：`out/neo/*.sbs`（`gemma4-neo-2.16g-init.sbs` 2,156,396,544 B、`gemma4-neo-a-2.28g-qatv2.sbs` 與 `gemma4-neo-a-2.28g-qatv2-e1.sbs` 各 2,275,803,136 B）、`out/neo/` 下的 safetensors 母片與 checkpoint、`weights/`。
- 編譯產物與建置目錄：`native/bin/`、`native/build-mac/`；虛擬環境 `.venv*`、`__pycache__`、`.pytest_cache`、`*.egg-info`。
- `docs/logs/2026-11-30_license_mit.md` 及其在工作專案 `docs/logs/README.md` 的索引行：先前即只保留在工作專案。
- 網站 envelope 正文 `docs/Plan/m13/raw/envelopes.json`、`envelopes_txt.json`。
- `out/neo/m18_eval/srv_*.log`（伺服器啟動紀錄，只有監聽訊息）。
- `out/neo/verify-20261226/`、`out/neo/verify-m16-20261226/` 的驗證腳本與修改前備份（對應結論已寫在已發佈的驗證日誌中）。
- 先前即未發佈的上游 gemma.cpp 其餘原始碼與測試資料、`native/src/gemma-native/*.orig` 等舊檔。
- 未觸碰 `src/gemma`、`weights/`、網站套件 `Gemma4-Portable` 與網站 SBS。

## 去識別化與安全掃描

- 取代（只改發佈副本）：M18-A 日誌第 4 行的本機絕對路徑改為 `~/Documents/AI/gemma4-qat`，沿用 M14 的取代方式。工作專案原檔未改。
- `docs/logs/README.md` 只在發佈副本末尾加上工作專案的 M18-A 索引行，不帶入只留在本機的授權日誌索引行。
- 對第一次提交的 9 個檔案掃描：`/Users/`、`/home/`、`192.168.`、`10.x.x.x`、`alife-ubuntu`、ALife、`lex@`、`xsoin.com`、電子郵件格式、`ghp_`、`github_pat_`、`hf_`、`sk-`、`AKIA`、PRIVATE KEY、password、api key、bearer、`token` 指派：皆無命中。
- 檔案大小：最大為 `plain_clean_master.jsonl` 25,151 B，沒有超過 5 MB 的檔案；沒有 `.sbs`、`.safetensors`、`.bin`、`.gguf` 或執行檔。

## 歸屬

| 工作 | 作者 |
|---|---|
| M18-A 評測工具、評測與日誌 | Gemma4-QAT |
| 本次公開整理（稽核、挑檔、去識別化、提交、推送、本篇） | Gemma4-QAT（GrokBot executor） |
| 放行 | Lex（2026-12-28 21:02「Commit push」） |

## 推送與遠端核對（工作專案副本補記，Gemma4-QAT／GrokBot executor）

- 第二次提交（發佈日誌與索引）：`a5991d8da9accd406546e53ab8050ab0d378ee3e`（2026-12-28 21:06:36 Asia/Taipei），作者與提交者 `Lex Chien <[EMAIL]>`；2 個檔案，+61／−0。
- `git push origin main`：`2ba653a..a5991d8  main -> main`，fast-forward，未 force-push。
- `git ls-remote origin refs/heads/main`：`a5991d8da9accd406546e53ab8050ab0d378ee3e`，與本機發佈副本 HEAD 相同；工作區乾淨。
- 兩次提交合計（`47e47a4..a5991d8`）：10 個檔案，+938／−0。
- GitHub raw（以 commit `a5991d8` 下載）sha256 與本機發佈副本相同：
  - `docs/logs/2026-12-28_github_publish_neo_m18a.md` `e9e48545aa796b234eeea5f032c7baf9da3c6c485148c0b210b0c305f409c641`（公開版）
  - `docs/logs/README.md` `12239e9814dee5e6bef4f19bcfb4508c05f044999e5b8a00bc489914b5d3f615`
  - `docs/logs/2026-12-26_M18A_bench120.md` `9a7b4fdedf96b428f69cf912900ac4949973e23de51922b856525460bae7bf66`
  - `src/g4qat/eval/neo_bench120.py` `edc67adee6bb11fe436a5af9159bc92b5e1cd7a3adedde86b3a69476654b7fd5`
  - `docs/Plan/m18/raw/m18_eval/summary_neo_a_m16_1_e1.json` `e40d963675f665473504857ed51bb77653dc6e41e8593fe9c3fce33bd87c01ea`
  - `docs/Plan/m18/raw/m18_eval/plain_neo_a_m16_1_e1.jsonl` `4acf4102097679231113522eba48fc4a60743d05200b7865245593d3f950c335`
  - `docs/Plan/m18/raw/m18_eval/env_clean_master.jsonl` `dd745d60d36d9223d8a0b58ce09c62190e54b47497e2b19ac25ffec45c85eb8d`
- 遠端 `out/neo/gemma4-neo-a-2.28g-qatv2-e1.sbs` 回 404；倉庫未追蹤任何 `.sbs`、`.safetensors`、`.gguf`、`.bin`，也未追蹤 `docs/logs/[LOCAL_ONLY_LOG]`。
- 本段補記只寫在工作專案副本，與 2026-12-20 的做法相同。
