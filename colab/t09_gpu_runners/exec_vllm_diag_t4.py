import os, subprocess, sys
from pathlib import Path
print("UPLOAD_FILES:", sorted(p.name for p in Path("/content/t09_work/upload").glob("*")), flush=True)
env = os.environ.copy()
env["VLLM_USE_V1"] = "0"
env["VLLM_ATTENTION_BACKEND"] = "XFORMERS"
in_p = "/content/t09_work/upload/t09_full_dev_risk_llm_input.jsonl"
for mid, q, tag in [
    ("Qwen/Qwen3-8B-AWQ", "awq", "Qwen3_8B_AWQ_Smoke30"),
    ("Qwen/Qwen3-4B-Instruct-2507", "none", "Qwen3_4B_FP16_Smoke30"),
]:
    print(f"=== TESTING {mid} (quant={q}) ===", flush=True)
    p = subprocess.run([
        sys.executable, "/content/t09_work/runners/run_vllm_t09.py",
        "--model-id", mid, "--quantization", q,
        "--input-jsonl", in_p,
        "--output-jsonl", f"/content/t09_out/vllm_smoke/{tag}.jsonl",
        "--history-mode", "R5_HYBRID", "--tag", tag,
        "--limit", "30", "--chunk-size", "30",
    ], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(f"EXIT={p.returncode}", flush=True)
    lines = (p.stdout or "").splitlines()
    for ln in lines[-35:]:
        print(ln, flush=True)
