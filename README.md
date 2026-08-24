# ChatSEU-Align

一个面向大模型实习面试的最小对齐项目：用 `Qwen/Qwen3-4B-Instruct-2507` 实作校园问答 Agent、RAG/工具调用、assistant-only QLoRA SFT、人工偏好标注、DPO、可验证奖励 GRPO 和冻结评测。

项目不接入真实教务系统。工具记录是合成数据，`data/sources` 当前是明确标记的示例文档，不应当作东南大学真实事实引用。

## 已实现

- 有边界的 Agent 状态机：严格 JSON action、参数校验、最多两次工具调用、失败降级、引用与 trace。
- 可重复数据：模板族隔离切分、JSONL schema 校验、数据哈希和运行 manifest。
- 训练：4-bit NF4 QLoRA SFT、基于人工/规则偏好的 DPO、小型分项奖励 GRPO。
- 评测：工具 exact match、参数 F1、引用精度、事实 groundedness、拒答 precision/recall 和 bootstrap 区间。
- 服务：FastAPI 普通/SSE chat 接口，Gradio 标注 UI 和冻结报告比较 UI。

## 远程环境

当前模型和训练环境位于服务器，不存入 Git：

```text
project: /home/lhs/local/chatseu-align
python:  /mnt/local2/lhs/chatseu-align-env/bin/python
cache:   /mnt/local2/lhs/chatseu-align-cache
model:   Qwen/Qwen3-4B-Instruct-2507
revision: cdbee75f17c01a7cc42f958dc650907174af0554
```

运行 GPU 命令前设置：

```bash
export CUDA_VISIBLE_DEVICES=3
export HF_HUB_CACHE=/mnt/local2/lhs/chatseu-align-cache
export HF_HUB_OFFLINE=1
export PYTHON_BIN=/mnt/local2/lhs/chatseu-align-env/bin/python
```

## 一键 Smoke

```bash
bash scripts/run_pipeline.sh smoke
```

也可分别运行 `prepare`、`sft`、`preferences`、`dpo`、`grpo`、`evaluate`。smoke 固定为 8 条 SFT 数据和各 2 个训练 step，目的是验证全链路，不用于宣称模型准确率提升。

已完成的 5-case 冻结比较中，Base/SFT/DPO 的工具 exact match 都是 `0.8`，而 intent accuracy 分别是 `0.4/0.2/0.2`。这是小样本负结果，不是微调提升；完整表格和失败解释在面试复盘文档中，原始报告保存在远程 `artifacts/final/{base,sft,dpo}`。

## 测试与服务

```bash
python -m pip install -e ".[dev,app]"
python -m pytest -q
uvicorn chatseu.serving.api:app --host 0.0.0.0 --port 8000
python apps/annotation.py
python apps/demo.py
```

接口包括 `/health`、`/v1/chat` 和 `/v1/chat/stream`。默认模型延迟加载，因此健康检查不会占用 GPU。

训练设计、失败结果和面试追问见 [docs/interview-guide.md](docs/interview-guide.md)。
