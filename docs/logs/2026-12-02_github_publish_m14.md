# 2026-12-02 M14 公開更新（UTC+8）

依據：Lex 於 2026-12-02 15:43（Asia/Taipei）回覆「同意」，同意把 M14（Jetson Orin Nano Super 板端訓練）結果推到公開倉庫 https://github.com/LexChien/gemma4-qat。

## 做法（沿用 2026-11-22 的整理方式）

- 在乾淨副本 `~/Documents/AI/gemma4-qat-publish` 工作，不把工作專案變成 git 倉庫；從工作專案挑檔、路徑去識別化後複製。
- 純新增，不改既有程式與歷史；不 force-push、不改寫歷史。
- 作者：@LexChien（noreply 信箱，同前次 README 提交）。

## 新增內容

| 路徑 | 內容 |
|---|---|
| `docs/Plan/m14/00_board_lowmem_design.md` | 板端低記憶體設計報告（方案 A–D，選 D） |
| `docs/Plan/m14/tools/` | `m14_optd_train.py`（微測）、`m14_optd_train_v2.py`（185 步訓練器）、`m14_teacher_prep.py`（Mac 預算教師隱層）、`m14_run.sh`／`m14_eval_run.sh`（啟動器）、`m14_board_eval.py`（板端評測）、`m14_build.sh`（`m13_build.sh` 路徑複本）、`m14_cuda_check.py`、`m14_install_torch.sh`、`build_gemma_native.sh`、`smoke_ft185.sh`、`hwy_iguana_gcc11_workaround.md` |
| `docs/Plan/m14/raw/` | 匯出／建置／verify 紀錄；`board_train/`（run185、stab30 與兩次中止的步進 jsonl／log、parity、step1／step5、教師紀錄）；`board_eval/`（四組評測答案 jsonl、STATUS、評測 log）；`board_smoke/` |
| `docs/logs/2026-12-02_*.md` | jetson_migration、board_lowmem_design、board_optionD_{microbench,stage1_stability,stage2_3,stage4_plain,stage4_envelope}，以及本篇 |
| `README.md` | 新增 M14 段落（只放實測數字）、M14 SBS 的大小／sha256、目錄與重現步驟 |
| `docs/logs/README.md` | 索引新增 8 行 |

## 刻意排除

- **權重與 SBS**：`gemma4-e2b-m14b185-q4emb.sbs`（2,622,554,112 B，sha256 `6bf07ac04ffedfda87e070b36b35596048b979f308674a2855a403b558151842`）。與 M13 ft185 同樣 > 2 GB（依本倉庫 README 既有記載，Release 附件與 LFS 單檔上限皆為 2 GB），且 `.gitignore` 已排除 `*.sbs`、`*.safetensors`。沿用 M13 作法：README 只記大小與雜湊。未使用 Release、LFS 或其他託管服務。
- LoRA checkpoint（`step_*_lora/opt.safetensors`）、教師隱層 `teacher_gen185.safetensors`（218 MB）、訓練／驗證資料 `train.jsonl`／`valid.jsonl`（含網站 envelope 蒸餾資料）。
- 網站 envelope 正文 `envelopes.json`（板端評測用的副本也不上傳）。
- tegrastats 原始取樣（約 12 MB）、`install_torch.log`、cmake 建置紀錄、`board_facts.txt`、`src_sha256_*`、LAN 同步與 manifest 腳本（`sync_alife_private_pair.sh`、`sha256_manifest_verify.sh`、`configs/*.env`、`log/*.sha256`）。
- 未觸碰 `src/gemma`、`weights/`、網站套件 `Gemma4-Portable` 與網站 SBS；沒有 llama.cpp／GGUF 內容。

## 去識別化與安全掃描

- 取代：本機絕對路徑 → `~/…`；網站專案路徑 → `$WEBSITE_ROOT`；板端 `/home/…` → `~`；LAN IP → `<lan-ip>`；SSH 別名 → `jetson-board`；SSH 金鑰檔名 → `<ssh-key>`；規則檔路徑 → `<framework>`；網站政策／schema 名稱 → `site-policy`／`site-chat-v1`；擁有者信箱 → `<owner-email>`。
- 以 ripgrep 掃描待上傳檔案：`ghp_`、`github_pat`、`hf_`、`sk-`、`AKIA`、`BEGIN … PRIVATE KEY`、password、api key、bearer、token 指派、`/Users/`、`/home/`、`192.168`、電子郵件：皆無命中（`token\s*[:=]` 樣式只命中 “time to first token” 的正規表示式）。
- 評測 jsonl 只含題目 id、模型答案與分數，未含 prompt 或 envelope 正文。
- 日誌中「未 commit／push」字樣是當時的工作狀態紀錄，保留原文。

## 驗證與提交

見下方「提交紀錄」。

## 歸屬

| 工作 | 作者 |
|---|---|
| M14 板端訓練、匯出、評測、日誌 | Gemma4-QAT（GrokBot executor） |
| 本次公開整理（挑檔、去識別化、README、此日誌） | Gemma4-QAT（GrokBot executor） |
| 放行與帳號 | Lex Chien（2026-12-02 15:43「同意」） |

## 提交紀錄

- 提交：`c430290fd8d622382cb3ef33853ceead36e8d9b8`（2026-12-02 15:46 Asia/Taipei；63 個檔案，+6,295／−4）
- 推送：`git push origin main`，fast-forward `96322e0..c430290`；未 force-push、未改寫歷史
- 網址：https://github.com/LexChien/gemma4-qat/commit/c430290fd8d622382cb3ef33853ceead36e8d9b8
- 遠端驗證：`git ls-remote` 的 `refs/heads/main` 為 `c430290f…`；從 raw.githubusercontent.com 以該 commit 下載後，sha256 與本機相同：
  - `README.md` `01b4f3905eb78ed0576eed69342d87c530ebe9e33602e068e35fa8b888d2dbf7`
  - `docs/Plan/m14/tools/m14_optd_train_v2.py` `445e5ae32529786fd5299f771d621dab92850d38f073e0410c8cca5d68722bce`
  - `docs/Plan/m14/raw/board_eval/set_m14b185.jsonl` `c9504fb764598cc69d262827f4b72510d2b7c78199e643e47c4188361e14bd47`
  - `docs/Plan/m14/raw/board_eval/setenv_m14b185.jsonl` `ca6ec165a4b98d02037a12500be59c7243cbd0161d9ec6d424ca961bde26686b`
- 倉庫中不存在 `.sbs`（`out/m14/…sbs` 在遠端為 404）；沒有 Release 附件。
