"""Quick 30s Hardware-FP16 + Length-Sorted Benchmark on live T4 (SM 7.5 has FP16 Tensor Cores, NOT BF16!)."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

CODE_DIR = Path("/content/tscs_v3_code")
PACK_DIR = Path("/content/t08_dev_pack")
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tscs_alpha.v3.embeddings.runner import read_jsonl
from tscs_alpha.v3.event_extraction.schema import SYSTEM_PROMPT_T08_ZH, build_t08_semantic_prompt, validate_t08_extraction_output

cap = torch.cuda.get_device_capability(0)
print(f"GPU: {torch.cuda.get_device_name(0)}, SM={cap} -> native_bf16={cap[0] >= 8}", flush=True)
docs_f = read_jsonl(PACK_DIR / "dev_forecasts_orig_7041.jsonl")[:256]
texts_f = [d["text"] for d in docs_f]
# Sort by length for zero padding waste!
order = np.argsort([len(t) for t in texts_f])
texts_sorted = [texts_f[i] for i in order]

for name, mid, rev, pool in [
    ("qwen3_emb_0.6b", "Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "last"),
    ("bge_m3", "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "cls"),
]:
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, padding_side="left" if pool == "last" else "right")
    mdl = AutoModel.from_pretrained(mid, revision=rev, dtype=torch.float16).cuda().eval()
    torch.cuda.synchronize()
    t0 = time.time()
    all_v = []
    tot_tok = 0
    with torch.inference_mode():
        for i in range(0, len(texts_sorted), 64):
            enc = tok(texts_sorted[i:i+64], padding=True, truncation=True, max_length=1024, return_tensors="pt").to("cuda")
            tot_tok += int(enc["attention_mask"].sum().item())
            h = mdl(**enc).last_hidden_state
            v = h[:, -1] if pool == "last" else h[:, 0]
            v = torch.nn.functional.normalize(v.float(), p=2, dim=-1)
            all_v.append(v.cpu().numpy())
    torch.cuda.synchronize()
    dt = time.time() - t0
    mat = np.vstack(all_v)
    finite_ok = bool(np.isfinite(mat).all())
    print(f"  [FP16 {name}] {len(texts_sorted)/dt:.1f} docs/s | {tot_tok/dt:.0f} tok/s | finite={finite_ok} | norm={np.linalg.norm(mat[0]):.4f}", flush=True)
    del mdl
    torch.cuda.empty_cache()

# Benchmark Qwen3-4B-Instruct-2507 in hardware FP16 (batch=8)
llm_id, llm_rev = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
tok = AutoTokenizer.from_pretrained(llm_id, revision=llm_rev, padding_side="left")
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
mdl = AutoModelForCausalLM.from_pretrained(llm_id, revision=llm_rev, dtype=torch.float16, device_map="auto").eval()
sample8 = read_jsonl(PACK_DIR / "dev_llm_audit_t08_400_v2.jsonl")[:8]
prompts = [
    tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT_T08_ZH},
         {"role": "user", "content": build_t08_semantic_prompt(d["document_id"], d["text"])}],
        tokenize=False, add_generation_prompt=True
    )
    for d in sample8
]
enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
torch.cuda.synchronize()
t0 = time.time()
with torch.inference_mode():
    gen = mdl.generate(**enc, max_new_tokens=420, do_sample=False, pad_token_id=tok.pad_token_id)
torch.cuda.synchronize()
dt = time.time() - t0
in_len = enc["input_ids"].shape[1]
ok_j, ok_s, gtoks = 0, 0, 0
for j, d in enumerate(sample8):
    g_ids = gen[j][in_len:]
    gtoks += int((g_ids != tok.pad_token_id).sum().item())
    raw = tok.decode(g_ids, skip_special_tokens=True)
    v = validate_t08_extraction_output(raw, d["text"], d["document_id"])
    ok_j += int(v["json_valid"])
    ok_s += int(v["schema_valid"])
print(f"  [FP16 Qwen3-4B bs=8] {len(sample8)/dt:.2f} docs/s | {gtoks/dt:.0f} gen_tok/s | json={ok_j}/8 | schema={ok_s}/8 | dt={dt:.1f}s", flush=True)
del mdl
torch.cuda.empty_cache()
