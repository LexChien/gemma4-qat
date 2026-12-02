# M14 方案 D：階段 1 穩定性測試（30 步，M13 式 4 SFT + 1 KL）

- 日期：2026-12-02（Asia/Taipei）
- 核准：Lex 04:32 卡片「同意：先跑穩定性測試，再跑完 185 步和評測」（由 CSDN agent 轉達）
- 執行：Gemma4-QAT（GrokBot executor），板子 `jetson-board:~/gemma4-qat`，Mac `board-lab/` 同步
- 規則 v14 sha 複核（04:33、05:27）：GLOBAL_STANDING_RULES `e69c0057…b83a`、AIWORK_EXECUTION_RULES `335d87a7…7408`，一致
- 未使用任何 AI CLI、llama.cpp；未動 src/gemma、weights/、Gemma4-Portable、ALife；未 commit／push；Mac 未刪檔

## 結論：PASS

| 判準 | 結果 |
|---|---|
| RSS、CUDA reserved 最後約 10 步持平 | CUDA reserved 1458MB（step 9–30 不變）；maxalloc/step 1310MB、alloc_end 397MB 全程不變；RSS step 21–30 為 2777→2787MB（線性斜率 1.04 MB/step）。step 20→21 跳 +62MB（剛好在 step 20 存 checkpoint 之後），step 10 存檔後沒有類似跳升 |
| 可用 RAM 不低於約 1.5GB | avail_min 2238MB（含 probe 與 30 步） |
| swap 不增加 | SwapFree 起 2323MB，最低 2321MB，結束 2321MB |
| 不崩潰 | rc=0，cuda_ooms=0，dmesg 無 out of memory |
| loss 在 M13 範圍內 | 見下表，每 5 步平均與 M13 同步數幾乎一致（相同 seed 0 batch 順序） |

185 步外推（保守，用全程 RSS 斜率約 4.8 MB/step）：RSS 約 3.7GB，可用 RAM 約 1.6–1.8GB 仍高於 1.5GB；runner 守門 1000MB 會中止。以最後 10 步斜率則只增約 160MB。

## loss 對照（5 步窗平均）

| 步 | 板 SFT | M13 SFT | 板 KL | M13 KL | 板 gen_ce | M13 gen_ce |
|---|---|---|---|---|---|---|
| 5 | 0.4409 | 0.4821 | 0.0024 | 0.0023 | 5.2305 | 5.308 |
| 10 | 0.7338 | 0.7364 | 0.0028 | 0.0030 | 5.2356 | 5.235 |
| 15 | 0.4523 | 0.4520 | 0.0083 | 0.0020 | 5.0982 | 5.116 |
| 20 | 0.9201 | 0.9189 | 0.0142 | 0.0039 | 5.1669 | 5.152 |
| 25 | 1.0895 | 1.0878 | 0.0035 | 0.0039 | 5.0318 | 5.024 |
| 30 | 0.5662 | 0.5678 | 0.0023 | 0.0021 | 4.3624 | 4.366 |

M13 來源：`out/m13/work/ft/train.log`（第 2 次執行）。step 1：板 SFT 0.2724／M13 0.2760。KL 在 step 14（0.0305）與 step 17（0.0595）單步偏高，使 15、20 窗高於 M13，但仍在 M13 全程範圍內（M13 step 40 窗 0.0379）；之後回到 M13 水準。grad_norm 0.71–15.95（step 25 單步 SFT 2.376 時）。最長樣本 probe（957 token，445 target）：CE 0.4496，VmHWM 2830MB，cuda maxres 1626MB。

## 速度

全程 2700.9 s（含 setup 與 probe）；30 步平均 89.15 s/step（84.1–94.4）；每步約 4×17.5 s SFT + 18 s KL。

## NvMap error 12

stderr 共 3 組 `NvMapMemAllocInternalTagged: 1075072515 error 12` + `NvMapMemHandleAlloc: error 0`（6 行），只出現在 probe 與 step 1 附近，step 2–30 沒有新增。PyTorch 記錄 alloc_retries=1、num_ooms=0：判讀為 nvmap 一次 cudaMalloc ENOMEM，PyTorch 釋放快取後重試成功，非致命，之後不再發生。

## 嘗試紀錄

| 版本 | 期間 | 結果 |
|---|---|---|
| v2a | 04:37–04:48，step 1–7 | 中止：缺 sliding window（512）遮罩，step 1 SFT 0.3415（M13 0.2760），probe CE 1.53。檔名改為 `*stab30_nowindow_aborted*` |
| v2b `82fb4c8b…168e` | 04:49–05:05，step 1–10 | 中止：RoPE 快取以 (type, L) 為 key 無上限，cuda maxalloc 1317→1367、reserved 1422→1506 持續上升。檔名改為 `*stab30b_ropecache_aborted*` |
| v2c `445e5ae3…2bce` | 05:06:07–05:51:12，step 1–30 | PASS（本文） |

## 偏離說明

SFT 使用全長序列（最長 957，同 M13），不是「seq 384」：截到 384 時 737 筆訓練資料中有 545 筆沒有 target（82,591 個 target token 只剩 23,575）。KL 維持 gen_len 384。

## 檔案與 SHA-256

| 檔案 | sha256 |
|---|---|
| tools/m14/m14_optd_train_v2.py（v2c） | 445e5ae32529786fd5299f771d621dab92850d38f073e0410c8cca5d68722bce |
| tools/m14/m14_run.sh | 75ecbfdc7f378431871bc074a9f4d35099f20869940af1cb2cf4268d17098df2 |
| tools/m14/m14_teacher_prep.py（加 --gen-only） | 184c5d15ec84a79af55045560f4bb4e4a2f245502a1d7e844c224926637cabf6 |
| results/m14/teacher_gen185.safetensors（217,980,642 B） | 566d859bb6071973881c7c1de8b0d50f08ed415d552504f1318820de5a9cfbcf |
| results/m14/data/train.jsonl | 98d06a55506b31aa7a299e2f020d8c658363f96747c6deb9e162f44411749b08 |
| results/m14/data/valid.jsonl | 6134acf362e5c03d5dd3220a7e0344d2ff3a403565a944a4f8cee727c57dec1e |
| results/m14/stab30.steps.jsonl | 77d06cf0f6b968c4bbf0a380d8be750e2f3ee6ffd00d51f140f4ac7fc2ced627 |
| logs/m14/stab30.log | d6cf9251e27aaef97e599c171f6c3e2a69da6b8523de4cca045e4ad6b99161d3 |
| ckpt/m14_stab30/step_000030_lora.safetensors（板端，不同步） | f1359deaaaca369cf21059d3e7f9d328f46269b5bf8ab081f939d962676f4b78 |

其他：`logs/m14/stab30.{stderr.txt,tegrastats.txt,runner.txt}`、`logs/m14/STATUS_stage1.md`。

## 下一步

階段 2：185 步 4+1 完整訓練，背景執行（setsid nohup），每 25 步存 checkpoint，每 50 步驗證集評測，進度在 `logs/m14/STATUS_stage2.md`。

## 歸屬

| 工作 | 作者 |
|---|---|
| 訓練程式 v2a–v2c、runner、teacher 資料、穩定性測試執行、本日誌 | Gemma4-QAT（GrokBot executor） |
| 核准與轉達 | Lex Chien（核准）、CSDN agent（轉達） |
