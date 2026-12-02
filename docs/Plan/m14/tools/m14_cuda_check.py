"""M14: verify the venv torch sees CUDA on Orin and run a small matmul. Author: Gemma4-QAT (GrokBot executor)."""
import json, time, torch, sys
r = dict(python=sys.version.split()[0], torch=torch.__version__, torch_file=torch.__file__, cuda_build=torch.version.cuda,
         cudnn=torch.backends.cudnn.version(), cuda_available=torch.cuda.is_available())
if r["cuda_available"]:
    r["device"] = torch.cuda.get_device_name(0); r["capability"] = torch.cuda.get_device_capability(0)
    p = torch.cuda.get_device_properties(0); r["total_mem_mb"] = p.total_memory // 2**20; r["sm_count"] = p.multi_processor_count
    a = torch.randn(1024, 1024, device="cuda"); b = torch.randn(1024, 1024, device="cuda"); c = a @ b; torch.cuda.synchronize()
    ref = (a.cpu() @ b.cpu()); r["fp32_matmul_max_abs_err"] = float((c.cpu() - ref).abs().max())
    for dt in (torch.float32, torch.bfloat16):
        x = torch.randn(2048, 2048, device="cuda", dtype=dt); torch.cuda.synchronize(); t = time.time()
        for _ in range(10): y = x @ x
        torch.cuda.synchronize(); r[f"tflops_2048_{str(dt)[6:]}"] = round(10 * 2 * 2048**3 / (time.time() - t) / 1e12, 3)
    r["bf16_supported"] = torch.cuda.is_bf16_supported()
print(json.dumps(r, indent=1))
