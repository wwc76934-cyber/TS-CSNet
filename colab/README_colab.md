# Colab 运行手册（TS-T07 用）

只有文本语料（公告原文的解析文本、预告原因文本）上传到你自己的 Google Drive；行情数据、模型权重、凭证都不上传。

## 0. 准备（本地，一次）

```powershell
cd D:\QuantProjects\tscs-alpha
# 打包语料（只含公开公告文本与 Eastmoney 公开预告字段）
D:\QuantProjects\regime-factor\.venv\Scripts\python.exe -B scripts\v3_t06_09_pack_corpus_for_colab.py
# 生成 data\text\colab_upload\corpus_*.jsonl 与 SHA256SUMS.txt，手动上传到 Drive: MyDrive/tscs_v3/corpus/
```

## 1. Colab 单元格

```python
# 1) 挂载 Drive，固定目录
from google.colab import drive; drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/tscs_v3'
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python -c "import torch;print(torch.__version__, torch.cuda.is_available())"

# 2) 取代码（只读公开仓库分支）并安装固定版本依赖
!git clone --depth 1 -b ts/v3-t06-research https://github.com/wwc76934-cyber/TS-CSNet.git /content/tscs
%cd /content/tscs
!pip install -q -r colab/requirements-v3-colab.txt

# 3) 校验语料指纹
!cd $ROOT/corpus && sha256sum -c SHA256SUMS.txt

# 4) 冒烟测试：吞吐量实测（约 5 分钟），结果写到 Drive
!python -B scripts/v3_t06_07_embedding_smoke.py --model Qwen/Qwen3-Embedding-0.6B \
    --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --pooling last --max-len 2048 --batch 16 \
    --n-reason 2000 --n-pdf 150 --out $ROOT/emb/smoke_qwen3_0.6b \
    --corpus $ROOT/corpus/corpus_em_reasons_2012_2021.jsonl,$ROOT/corpus/corpus_cninfo_sample_text.jsonl
# 结果：outputs/v3_research/t06/compute/e3_smoke_cuda_*.json（在 /content/tscs 下），请复制回 Drive
!cp outputs/v3_research/t06/compute/e3_smoke_cuda_*.json $ROOT/
```

## 2. 断点与完整性

* 输出按 25–500 篇一个分片写入，完成的分片带 `.done`（内容为向量 SHA-256）；重跑自动跳过。
* `manifest.json` 锁定模型、修订号、池化方式、最大长度、语料指纹；不一致会拒绝续跑。
* `tscs_alpha.v3.embeddings.runner.verify_output(<dir>)` 校验分片行数、哈希与数值有限性。
* CUDA OOM 时批大小自动减半。

## 3. 固定的模型修订号（2026-12-24 从 Hugging Face API 读取）

| 模型 | 修订号 | 用途 |
|---|---|---|
| Qwen/Qwen3-Embedding-0.6B | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | 主 embedding |
| BAAI/bge-m3 | `5617a9f61b028005a4858fdac845db406aefb181` | 对照（2024 年权重，截止更早） |
| Qwen/Qwen3-Embedding-4B | `5cf2132abc99cad020ac570b19d031efec650f2b` | 额度充足时 |
| Qwen/Qwen3-4B-Instruct-2507 | `cdbee75f17c01a7cc42f958dc650907174af0554` | 结构化抽取（只在层级 1–2 有正面结果后启用） |
