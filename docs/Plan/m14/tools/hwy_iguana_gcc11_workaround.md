# hwy iguana.cc GCC 11 ICE workaround (Jetson aarch64 only)

Applied only to the board copy `~/gemma4-qat/src/deps/highway/CMakeLists.txt`.
Do not copy this change over the Mac Website-Native or ALife originals.

## Failure

While building `hwy_contrib` at `-O3` with GCC 11.4.0 on aarch64:

- file: `hwy/contrib/iguana/iguana.cc` (via `iguana-inl.h:50`)
- GCC ICE: `internal compiler error: in initialize_matrix_A, at tree-data-ref.c:3976`
- GIMPLE pass: first `ldist`, then `vect` if `-fno-tree-loop-distribution` is used
- Specialization: `hwy::N_SVE::DecompressStatic`
- `libgemma` does not include iguana; it uses thread_pool, vqsort, and math from hwy_contrib.

## Workaround

Compile only `iguana.cc` at `-O1`. Confirmed the object builds. Other files stay `-O3`.

Author: Gemma4-QAT (GrokBot executor), 2026-12-02 Asia/Taipei
