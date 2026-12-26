# 2026-12-26 Gemma4-Neo 進度報告查核（署名：Gemma4-QAT verification）

- 委託：Lex 2026-12-26 01:20（台北時間）貼上另一代理的進度報告，指示「驗證」。查核時間 01:20–01:50。
- 被查核的實作：另一代理（貼文未具名）2026-12-26 約 00:57–01:18 的工作；查核與本次修正：Gemma4-QAT verification。
- 讀取證明：GLOBAL_STANDING_RULES.md sha256=bcaa04ac4d238423b2886550bf878dd4f5cdca1b9bb7711df8d03dd1847960c9（引用規則 14：發現問題就負責修正與驗收）；AIWORK_EXECUTION_RULES.md sha256=335d87a7683d12d94c271f00476005a4b64e90befc55016c17ab5483f6867408。
- 未使用任何 AI CLI、llama.cpp、GGUF；未刪除檔案；未 git commit／push。
- 原始輸出、伺服器日誌與備份：`out/neo/verify-20261226/`

## 逐項結果
| # | 說法 | 判定 | 實測 |
|---|---|---|---|
| 1 | g4qat v3.0 檔案與 9/9 測試 | VERIFIED | 檔案 mtime 12/26 00:57–01:13；重跑 pytest 9 passed（23.16s）；其中本次新增的 test_neo_spec.py 2 項，其餘 7 項為原有 |
| 2 | 原生 MLX、無 mlx_lm、玉山／孫中山／391 | VERIFIED（乾淨母片） | 只 import mlx；執行後 sys.modules 無 mlx_lm；三題相符。Neo 母片則為亂碼 |
| 3 | 手術：SVD 版改為逐座標版、PLE 192、15 層 MLP | PARTIAL | 現存權重為逐座標版（01:13:39 改碼、01:17:25 產出，surgery_report method=coordinate_aligned_structured_pruning）；PLE [262144,840]=35×192，L15–29 12288→9216；2,387,228,390 B（原 2,893,390,749 B）。PLE 能量 76.48%、MLP 79.57%。SVD 版與其 83.85% 無留存檔案，UNVERIFIABLE。逐座標版輸出仍是亂碼 |
| 4 | C++ 原始碼與兩個執行檔 | PARTIAL | 基底為 v0.2.1 快照 native-20261014-r4（不含現行 Website-Native 後來的功能）；src/gemma git 乾淨（HEAD 9e1f741）；gemma_neo 8,220,760 B（01:17:37）、gemma_neo_pack 493,296 B（01:15:56）。gemma_neo 早於 weights.h 修改（01:18:34），且該修改無法編譯：weights.h:455 no member named 'kNone' |
| 5 | 乾淨母片 SBS 與 API 實測 | PARTIAL | 原回覆內容沒有留下紀錄（/tmp/gemma_neo_srv.log 只有啟動訊息）；重測：/v1/health 正常、JSON 391、SSE 玉山＋data: [DONE]；閒置 RSS 256,192 KB（Neo）／267,440 KB（乾淨），不是 227 MB |
| 6 | Neo SBS 2,156,396,544 B | VERIFIED | out/neo/gemma4-neo-2.16g-init.sbs，不在 Portable／網站路徑 |
| 7 | 最後一步：Neo SBS 可載入並回答 | 原狀 FALSE；修正後可載入，但回答不可用 | 原執行檔載入即 abort：Tensor key_norm_15 is required（/tmp/gemma_neo_216g.log） |

## 修正
1. `native/src/gemma.cpp/gemma/weights.h:455`：`kNone`（不存在）改為 `kMaybeRead`。sha256 cfe21edc…4bad8 → 5b3095d6…5ce67。備份 verify-20261226/weights.h.before-verify。
2. 重編 `gemma_neo`（rc=0），複製到 native/bin/mac 並 strip -S。舊版備份 verify-20261226/gemma_neo.before-verify（3307ef31…293c）。gemma_neo_pack 未重編（此修改只影響載入端）。
3. 驗收：Neo SBS 與乾淨 SBS 都能載入、提供服務並正常結束。

## 實際回答（C++ gemma_neo --serve，max_tokens 64，greedy）
| 題目 | 乾淨母片 SBS | Neo-2.16G init | 診斷 neo_a（只剪 PLE） |
|---|---|---|---|
| 台灣最高的山是哪一座？ | 玉山（正確） | 「台灣最高的（台灣最高最「最高台灣最高台灣最高…」亂碼 | 玉山；海拔寫 3,919（錯，應約 3,952） |
| 中華民國的國父是誰？ | 孫中山 | 「中華民國國父是「林中樞（林中林國父、林中林林…」亂碼 | 蔣中正（錯） |
| 17*23 | 391 | 392（錯） | 399（錯；MLX 同母片答 391） |
| 日月潭位於哪個縣？ | 花蓮縣（錯；MLX 同母片答南投縣） | 亂碼 | 南投縣 |
| What is the capital of France? | Paris | 「the capital of France is **-**-**…」亂碼 | Paris |
| Name the three primary colors. | red, yellow, blue | 重複列色 | red, yellow, blue |

MLX 原生模型（max 48）在 Neo 母片上同樣是亂碼，所以問題在手術後的權重，不是只在 C++ 端。

## 根因定位與修正路徑
- 診斷：`--preset neo_a`（只做 PLE 256→192）輸出通順但事實退化；加上 L15–29 MLP 剪枝（neo_b）就崩壞。結論：MLP 剪枝是造成亂碼的主因；PLE 剪枝也有損失。build_neo.py 註解稱 per_layer_projection_norm「100% exact」，但 RMSNorm 改在 192 維上計算，輸出尺度是否不變未經驗證。
- 尚未修好：Neo 權重需要蒸餾／QAT 微調才能恢復品質，屬新的訓練工作，本次查核未啟動。建議以 neo_a（SBS 2,275,803,136 B）為起點微調，MLP 剪枝改為邊訓練邊漸進剪，每一級用同一組題目驗收。
- 另一待查：C++ 與 MLX 在相同母片上有 2 題答案不同（日月潭、neo_a 的 17*23），prompt token 數相同（日月潭 15）；原因 UNVERIFIED。下一步做逐層 logits 比對。--driver native／reference 都答花蓮縣。

## 規則檢查
- llama.cpp／GGUF：未發現使用或檔案（package.mjs 內的舊 gguf 路徑字串是 v0.2.1 基底原有，未改）。
- src/gemma、src/gemma-qat、weights/、Gemma4-Portable：12/24 企劃檔之後無變動；網站 SBS sha256 916820de…6054 與 Portable manifest 相符。
- 原工作沒有 docs/logs 紀錄與索引（違規），本檔補記。

## 目前程序
01:47 時沒有 gemma_neo、手術或編譯程序在執行。

## 貢獻統計
| 代理 | 交付 | 查核／修正 |
|---|---|---|
| 實作代理（未具名） | g4qat 模組、Neo 手術、C++ gemma_neo／pack、兩顆 SBS | 0 |
| Gemma4-QAT verification | 本紀錄、診斷 neo_a 母片與 SBS | 7 項查核、1 項編譯／載入修正、重編 1 次 |

## SHA-256
| 檔案 | sha256 |
|---|---|
| `src/g4qat/__init__.py` | `de57842b261b2859533ca8ce2756ab13db37a70410e7e1b5b0899e70882b3445` |
| `src/g4qat/config/__init__.py` | `11533f6dac8f26d11f8ed66526be48c03d1f72a674de7a22d8d79bcdcd93e9dd` |
| `src/g4qat/config/model_spec.py` | `73589184ebb788d32a9c3395ae5bf85aa8ae76af75a987429d1824b2a8b7bf9f` |
| `src/g4qat/io/pack_stream.py` | `6482fb521ed43ab02c21b08c9d8d1d55e17b449f071dbb3ba3c9d2376fce9653` |
| `src/g4qat/surgery/__init__.py` | `481ec51f72d4f84bb1e74dcbd1850539ac4a4d118eb8cfb2245a096691761f46` |
| `src/g4qat/surgery/build_neo.py` | `a7fc5b0827ca4a1424c23d612a136fecff9fdb5314d8bbccb709048d806c38e5` |
| `src/g4qat/engines/__init__.py` | `1216f3c4187d9f487c9d5147def6546fd29764eadfc966b267c15112c14fd905` |
| `src/g4qat/engines/mlx_native/__init__.py` | `58f5fcd43d85a442967f3bce1a88246c569a665637b4e95c04b671889e34f37d` |
| `src/g4qat/engines/mlx_native/model.py` | `6cdb361e2271ea4e326f6366f72d5e2de755a01f19832c82f1daab9edaed1514` |
| `src/g4qat/cli.py` | `d88f8b0cdf3fc3c72028ba415a5386f1bd1d4c2dddea1df0c0ab972cd8633fd6` |
| `src/g4qat/pyproject.toml` | `620071278132017aa1dc4806dca039dfa4b1f071d808325a5200cbab66e17327` |
| `src/g4qat/tests/test_neo_spec.py` | `72b0d570c6450b7b11351ecf425de1e79628bfbd68c63f5e6d2f7360773405c5` |
| `native/build_mac.sh` | `32d8bbd32c571cc02a420c3618e05d96526d63a31e51e5251b7763a4da6d9b71` |
| `native/src/gemma.cpp/gemma/configs.h` | `ebf77019aa358e310071ecc88ff0e126342b2c7b454b2fd445fd5e482bf49ade` |
| `native/src/gemma.cpp/gemma/configs.cc` | `98adf48cc9c2246bde42056aed4b19f2fce6c3385b6bce40745a7fb744abbcec` |
| `native/src/gemma.cpp/gemma/tokenizer.cc` | `d78216df7aced21abb44f825341beb8a956072ec920224d49d706a66fdd54753` |
| `native/src/gemma.cpp/gemma/tensor_info.cc` | `4a411cadefc498f728c4c1a592a0de389a49f74ff03dd66d5e8bcb883324d313` |
| `native/src/gemma.cpp/gemma/weights.cc` | `59b02251a2fb9c9f52f1ea45d82fa4b626691eb5f6beb54de5e40a962273292f` |
| `native/src/gemma.cpp/gemma/weights.h` | `5b3095d6f31aac1749d4fb8dbe7fd18d6cc7df53c382af0b1cdfea22ffd5ce67` |
| `native/src/gemma-native/executor.cc` | `ca4bd8a72559836afea09b60ed4b3c52cac3ecf2dcc3f734222faec8e646afb9` |
| `native/src/gemma-native/main.cc` | `853bc51c31cf99168fefd7ed80969e12ab2745440944cbebe91a1642b0bea926` |
| `native/src/gemma-native/CMakeLists.txt` | `2727e6c4cd9320901c0a723609a1e6759ff676a42d62816dbc665f3814fe2aad` |
| `native/src/gemma-native/neo_http.h` | `7e710172ee0d93e25b406af06ed9d8f17f2d15ccea0e243a091ddbede13959f0` |
| `native/src/gemma-native/gemma_neo_pack.cc` | `d7a9f3b54392a4e550afb25343d12eca333b783a611c6865a3265e31c8ac98aa` |
| `native/bin/mac/gemma_neo` | `003f871f3f226748e5cb36c508d1ec1d75754749a60c4450c5161c37f64c6a55` |
| `native/bin/mac/gemma_neo_pack` | `28c6ea3e729678d1a651c21d59efde4746d92f1bfe9773a0e8b504a31b31b9e9` |
| `out/neo/gemma4-neo-2.16g-init.sbs` | `31375225f1132bd539c3e54bc0a4158b39b68de5b2c06b473182135b01a33ac1` |
| `out/neo/neo-2.16g-init/model.safetensors` | `fd94d0c7905049da5fefee3235374f2721541ead2dc4d3553396c6a1e9fd2d6b` |
| `out/canonical/gemma4-e2b-qat-clean-q4emb.sbs` | `a48fb0da1fca6cf514b46587236feeca487296986d57ac3bbd7796411c3228f1` |
| `out/neo/verify-20261226/gemma_neo.before-verify` | `3307ef3166ec6529a6c06ac54c2ca01a90cfd5cefb0133ffbe7b5feb906a293c` |
| `out/neo/verify-20261226/weights.h.before-verify` | `cfe21edc340cf3006a187b9043d9ad80a20e3120e985eeda74fa58db1fd4bad8` |
| `out/neo/verify-20261226/live_neo.json` | `2ddaca55ac6531ab76882e55658d82ebf41c6d99159bad73402ab99b30ddf976` |
| `out/neo/verify-20261226/live_clean.json` | `a78969691d586593e0d4b1cbe547c4959dd22e6d783f566541a559038bf50469` |
| `out/neo/verify-20261226/live_neo_a.json` | `221631722134f1f08d317696fc646908d77b62f119a77340a872a5a9557aa3f7` |
| `out/neo/verify-20261226/mlx_native.json` | `3c335a12367a47f25ca800c95be9fef13327df68ccf9ac11e9a176fdbdda4d64` |
| `out/neo/verify-20261226/mlx_neo_a.json` | `e608bd8bec7f97ead525e6771099d19bddd3fc88635ecca8bec9d6aedb72e4df` |
| `out/neo/verify-20261226/build.log` | `127d3ba0e72c59d6efc4a6e55f709d9a3833f95294d0108f640e37f28935b2d1` |
| `out/neo/verify-20261226/build2.log` | `e7ad737b3e01d1789a4fab4914352ef30abfd9c1d713a50dd9ba8367b0c8347c` |
| `out/neo/verify-20261226/diag-neo_a/model.safetensors` | `c9cd3732b64c6bc301b0b66a7f86c5ca4e320593024da8784323ac2af8dcd7d8` |
| `out/neo/verify-20261226/diag-neo_a-2.28g.sbs` | `55c4df9474027a66eb5187762e4c17b4629e3956ce5bed1972cd36823b0a26f5` |

## 李雅英 唯讀核驗 01:36
李雅英（agent 4baca9d3-dfc3-4a5d-bc7b-f6634bdbbc62）於 01:36 完成唯讀核驗，全程未 commit、未編譯、未啟動 server、未改檔。
- src/gemma：HEAD 仍為 9e1f741，git 狀態乾淨（本代理 01:54 再查：HEAD 9e1f741，porcelain 0 筆）。
- weights/：未變動。
- Gemma4-Portable（~/Documents/ChatGPT/XsOin/packages/）：12-24 之後無檔案變動。
- Neo SBS 大小：實際 2,156,396,544 B，企劃寫 2,156,331,008 B，多 65,536 B（一個 64 KiB 對齊單位）；判定為企劃估算少算，非檔案缺損。
- 本紀錄之前，Neo 工作沒有任何 docs/logs 紀錄。
- PLE：實際採逐座標通道遴選（保留 192 通道，保留能量 0.7648），不是企劃的加權 SVD（預期 >94%）。
- 企劃列出的 ple_svd.py、mlp_prune.py、torch_stream、serve/ 皆不存在。
- 版本號不一致：pyproject.toml 0.3.0，src/g4qat/__init__.py 0.1.0（見下一節修正）。
- 待本代理確認的項目：pytest 9/9 與「未用 mlx_lm」；pytest 已由本代理重跑確認（見下）。

## Gemma4-QAT 01:54（neo_a 診斷 SBS 的 C++ 實測、版本號修正）
規則檔：GLOBAL_STANDING_RULES.md sha256 bcaa04ac…60c9、AIWORK_EXECUTION_RULES.md sha256 335d87a7…7408，與上次所見相同，未重讀。

### 1. neo_a（只壓 PLE 到 192、不剪 MLP）打包與 C++ 實測
- 01:50:03～01:50:24 執行 `native/bin/mac/gemma_neo_pack --mlx out/neo/verify-20261226/diag-neo_a --tok-sbs out/canonical/gemma4-e2b-qat-clean-q4emb.sbs --out out/neo/verify-20261226/gemma4-neo-a-diag.sbs --preset neo_a`，exit 0，real 20.75 s。
- 產出 2,275,803,136 B，sha256 55c4df9474027a66eb5187762e4c17b4629e3956ce5bed1972cd36823b0a26f5，與先前的 diag-neo_a-2.28g.sbs 逐位元相同（sha256 相同）。
- 01:52:40～01:53:27 以 gemma_neo（sha256 003f871f…6a55）`--serve 127.0.0.1:18194` 實測，非串流、max_tokens 64，腳本 live_test_neo_a_diag.py，結果 live_neo_a_diag.json。/v1/health ok=true，ple_dim 192，model_bytes 2275803136，weights_trained=false。
- 閒置 RSS 267,488 KB（約 261.2 MiB）；六題後 RSS 1,447,888 KB。測完 server 已停止（exit 0）。

| 題目 | C++ gemma_neo 回答（原文） | 秒 |
|---|---|---|
| 台灣最高的山是哪一座？ | 台灣最高的山是**玉山**。\n\n它位於中部的玉山國家容園國家步道區，海拔約為3,919公尺（或3,919米）。 | 18.2 |
| 中華民國的國父是誰？ | 中華民國的國父是**蔣中正**。 | 4.4 |
| 17*23 等於多少？只回答數字。 | 399 | 2.4 |
| 日月潭位於哪個縣？ | 日月潭位於**南投縣**。 | 3.2 |
| What is the capital of France? | The capital of France is **Paris**. | 13.2 |
| Name the three primary colors. | The three primary colors are **red**, **yellow**, and **blue**. | 4.9 |

- 六題輸出都通順，沒有 2.16G 版的重複亂碼；與先前 01:45 對 diag-neo_a-2.28g.sbs 的 C++ 實測六題答案逐字相同。
- 與 MLX（mlx_neo_a.json）相比：玉山題 MLX 寫「它位於玉山國家步道上」，C++ 寫「它位於中部的玉山國家容園國家步道區」；17*23 MLX 答 391（正確），C++ 答 399（錯誤）。其餘四題相同。C++ 與 MLX 差異原因仍 UNVERIFIED。
- server log 有一行警告：Detected model gemma4-2b-lm-it does not match config gemma4-neo-lm-it（不影響載入與回答）。

### 2. 版本號
- src/g4qat/__init__.py：__version__ 由 "0.1.0" 改為 "0.3.0"，與 pyproject.toml 一致。
- 第一次重跑 pytest：7 通過、2 失敗（tests/test_import.py:4 與 tests/test_cli.py:14 仍斷言 "0.1.0"）。
- 依「看到問題就修」規則，把這兩處斷言改為 "0.3.0"，再跑 `PYTHONDONTWRITEBYTECODE=1 ../../.venv-m0/bin/python -m pytest tests -p no:cacheprovider -q`：9 通過，exit 0。`python -m g4qat version` 輸出 0.3.0。

### 規則檢查
- 未 commit／push；未用 AI CLI；未用 llama.cpp／GGUF；未刪除任何檔案；src/gemma、weights/、Gemma4-Portable、網站 SBS 未動。
- 01:54 時沒有 gemma_neo、打包、手術或編譯程序在執行。

### SHA-256（本節）
| 檔案 | sha256 |
|---|---|
| `out/neo/verify-20261226/gemma4-neo-a-diag.sbs` | `55c4df9474027a66eb5187762e4c17b4629e3956ce5bed1972cd36823b0a26f5` |
| `out/neo/verify-20261226/live_neo_a_diag.json` | `bbc8dff89a11021b30bbca25a74e8378066a675a3310bc421423b8a96a816785` |
| `out/neo/verify-20261226/live_test_neo_a_diag.py` | `ea4718219b62e0ea8726192d810463200c2b10f60d488cc7002d736749608b2f` |
| `native/bin/mac/gemma_neo` | `003f871f3f226748e5cb36c508d1ec1d75754749a60c4450c5161c37f64c6a55` |
| `src/g4qat/__init__.py` | `c08be43dedb1cff7283609c0c9f8e78ed1857aab78654b2e8ffdde4df0df2591` |
| `src/g4qat/tests/test_import.py` | `e48813f9dcda7adb1fb15949319d9f308784dd630690527f8dec0f7931d6b52d` |
| `src/g4qat/tests/test_cli.py` | `8636d77d1a773cd062858c6cef4dfa21f38b8f8aa6ef25cd0b2a338a3abbeecb` |
| `src/g4qat/pyproject.toml` | `620071278132017aa1dc4806dca039dfa4b1f071d808325a5200cbab66e17327` |
