<div align="center">

# ChatSEU

**面向东南大学校园问答场景的 Agent / RAG 学习型项目**

规则路由 · 知识库检索与引用 · 有界工具调用 · DeepSeek 流式 Function Calling · QLoRA SFT / DPO / GRPO

</div>

> **数据边界**：本项目不接入真实教务系统，不需要校园账号或 Cookie。政策/规则知识来自 [data/sources](data/sources) 中带来源 URL 与抓取日期的公开页面快照；成绩、课表、空教室、日程等工具结果是明确标记为 `synthetic_mock` 的合成数据，不代表任何真实学生或教务记录。页面快照存在时效性，请以学校官网最新通知为准。

![ChatSEU 校园问答欢迎页](docs/assets/demo-welcome.webp)

## 界面预览

| 知识库检索与引用 | 工具调用 + 组合任务 |
| :---: | :---: |
| ![知识库检索](docs/assets/demo-rag.webp) | ![组合任务](docs/assets/demo-hybrid.webp) |
| 工具调用轨迹 | 深色主题 |
| ![工具调用](docs/assets/demo-tool.webp) | ![深色主题](docs/assets/demo-dark.webp) |

<p align="center">
  <img src="docs/assets/demo-mobile.webp" alt="移动端布局" width="300">
</p>

## 功能总览

### 可运行的校园问答 Web Demo

`apps/web_demo.py` 启动一个最小可运行的 ChatSEU 校园问答 Demo，复用项目内的文档切分、TF-IDF 检索与工具注册表：

- **规则路由划定边界**：成绩 / 课表 / 空教室 / 日程走工具；图书馆、校历、成绩复核等政策流程走 RAG；同时涉及数据与规则的问题走 `hybrid`。模型只在路由给定的候选能力内工作。
- **RAG 与引用溯源**：主题元数据预过滤 → TF-IDF 检索 → 过滤低分与模板化导语；回答中以 `[doc_id]` 标注依据，前端展示可点击的来源卡片和原文链接。
- **有界工具调用**：只向模型暴露路由命中的候选工具；Pydantic 校验参数；最多 3 步；同工具同参数按 MD5 指纹去重；缺少必填参数时先追问而不是猜测；工具结果统一标记 `synthetic_mock`。
- **DeepSeek 接入**：配置 `DEEPSEEK_API_KEY` 后，通过 OpenAI 兼容的 `/chat/completions` 流式接口使用原生 function calling；产生输出前出错会自动降级到本地模式。
- **零 Key 可运行**：未配置 DeepSeek 时使用本地规则 + TF-IDF 抽取式回答，完整覆盖路由、引用、工具 trace 与流式输出。
- **流式体验**：FastAPI + SSE；支持停止生成、开启新对话、Markdown 表格/列表/代码块、工具调用折叠卡片、明暗主题和移动端抽屉侧栏。前端零构建、无外部 CDN 依赖。
- **后端基础设施**：SQLite WAL 持久化（会话/消息/工具审计/幂等/任务/Outbox，带索引和参数化 SQL）、TTL+LRU 缓存与 single-flight 防击穿、滑动窗口限流、有界并发、MD5 幂等重放、SSE checkpoint 与重启恢复、事务 Outbox；配置 `REDIS_URL` / `KAFKA_BOOTSTRAP_SERVERS` 可切换可选 Redis / Kafka 适配器，不可用时自动回退本地实现。详见 [docs/backend-tech-stack.md](docs/backend-tech-stack.md)。

### 对齐实验与训练工具

- **有边界的 Agent 状态机**：严格 JSON action、参数校验、最多两次工具调用、失败降级、引用与 trace。
- **可重复数据**：模板族隔离切分、JSONL schema 校验、数据哈希和运行 manifest。
- **训练**：4-bit NF4 QLoRA SFT、基于人工/规则偏好的 DPO、小型分项奖励 GRPO。
- **评测**：工具 exact match、参数 F1、引用精度、事实 groundedness、拒答 precision/recall 和 bootstrap 区间。
- **辅助服务**：原有 FastAPI 普通/SSE chat 接口，Gradio 偏好标注 UI 和冻结报告比较 UI。

## 快速开始

环境要求：Python 3.10–3.12。

```bash
git clone https://github.com/iamlhs/ChatSEU.git
cd ChatSEU

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS / Linux: source .venv/bin/activate

python -m pip install -e ".[app]"
cp .env.example .env       # Windows 用 copy .env.example .env（可选）
python apps/web_demo.py    # 打开 http://127.0.0.1:8765
```

### 接入 DeepSeek

在 `.env` 中填写：

```dotenv
DEEPSEEK_API_KEY=sk-...
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

`.env` 已被 `.gitignore` 忽略，请勿把密钥提交到仓库。常用环境变量：

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` | DeepSeek API Key；留空则使用本地演示模式 | 空 |
| `DEEPSEEK_BASE_URL` | OpenAI 兼容接口地址 | `https://api.deepseek.com` |
| `DEEPSEEK_MODEL` | 模型名称 | `deepseek-chat` |
| `CHATSEU_DEMO_FORCE_LOCAL` | 设为 `1` 时强制本地模式 | 关闭 |
| `CHATSEU_DEMO_TEMPERATURE` | 采样温度 | `0.3` |
| `CHATSEU_DEMO_TIMEOUT` | DeepSeek 请求超时（秒） | `60` |
| `CHATSEU_HOST` / `CHATSEU_PORT` | 本地监听地址与端口 | `127.0.0.1` / `8765` |
| `CHATSEU_OPEN_BROWSER` | 设为 `1` 启动后自动打开浏览器 | 关闭 |
| `CHATSEU_STATE_DB` | SQLite 状态库路径（会话、审计、任务、Outbox） | `data/demo_state.sqlite3` |
| `CHATSEU_RATE_LIMIT` / `CHATSEU_RATE_WINDOW` | 每客户端滑动窗口限流次数 / 秒 | `30` / `60` |
| `CHATSEU_MAX_CONCURRENT` | 并发 chat 上限 | `8` |
| `CHATSEU_IDEMPOTENCY_TTL` | 幂等记录/重放 TTL（秒） | `300` |
| `CHATSEU_CACHE_TTL` / `CHATSEU_CACHE_MAX_ENTRIES` | TTL / LRU 缓存配置 | `60` / `256` |
| `CHATSEU_TASK_STALE_AFTER` | 任务心跳过期阈值（秒） | `300` |
| `CHATSEU_CHECKPOINT_EVERY` | 每多少个 token 事件写一次 checkpoint | `8` |
| `CHATSEU_OUTBOX_POLL_INTERVAL` | Outbox 后台轮询间隔（秒） | `1.0` |
| `REDIS_URL` | 可选；配置后启用 Redis 缓存 + ZSET Lua 限流，失败回退本地 | 空 |
| `KAFKA_BOOTSTRAP_SERVERS` / `KAFKA_TOPIC` | 可选；配置并安装 `kafka-python` 后启用 Kafka Outbox 发布 | 空 / `chatseu.events` |

没有 Key 也可以直接体验，例如：

- 图书馆几点关门？
- 借的书什么时候能续借？
- 成绩有疑问怎么申请复核？
- 查一下我 2026-fall 的成绩
- 我想看第 1 周的课表
- 2026-09-01 九龙湖第 3-4 节有空教室吗？
- 我 2026-fall 成绩怎么样？如果想复核该怎么申请？

### HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 单页 Web 界面 |
| `GET` | `/api/status` | 当前模式、模型、知识库来源、工具与示例问题 |
| `POST` | `/api/chat` | 非流式问答，返回 JSON（含 `citations`、`tool_trace`、`notices`） |
| `POST` | `/api/chat/stream` | SSE 流式问答 |
| `GET` | `/api/system` | 存储/缓存/限流/并发/Outbox 运行状态 |
| `GET` | `/api/audit` | 工具调用审计（支持 `tool`、`request_id`、`session_id`、`limit`） |
| `GET` | `/api/sessions` / `/api/sessions/{id}` | 会话列表与会话历史 |
| `GET` | `/api/tasks/{id}` | 长任务状态与 checkpoint 事件 |
| `POST` | `/api/outbox/dispatch` | 手动触发 Outbox 派发（本地演示/测试） |
| `GET` | `/health` | 健康检查 |

`/api/chat/stream` 的事件类型：`meta`、`citation`、`tool`、`token`、`notice`、`done`、`error`。

Chat 请求支持 `X-Client-Id`、`X-User-Id`、`X-Session-Id`、`X-Request-Id`、`X-Idempotency-Key` 请求头；响应会返回 `X-RateLimit-*`，幂等重放返回 `X-Idempotent-Replay: true`。限流命中返回 `429`，同幂等键但请求内容不同或同请求仍在处理中返回 `409`，并发槽位满返回 `503`。

## 系统架构

```mermaid
flowchart LR
    U[用户问题] --> R[确定性规则路由]
    R -->|政策 / 流程| K[主题预过滤 + TF-IDF 检索]
    R -->|成绩 / 课表 / 空教室 / 日程| T[有界工具调用]
    K --> E[引用证据 doc_id]
    T --> M{DeepSeek 在线?}
    E --> M
    M -->|是| D[流式 Function Calling]
    M -->|否 / 失败| L[本地规则 + 抽取式回答]
    D --> S[SSE: token / citation / tool / done]
    L --> S
```

### Demo 设计要点

1. **路由先于模型**：`route_query` 在任何模型调用前决定 `chat` / `rag` / `tool` / `hybrid`，并给出候选工具列表；DeepSeek 只能看到路由放行的工具 schema。
2. **RAG 检索**：`load_documents` 按标题切分 `data/sources` 下的 Markdown 快照；检索前按主题关键词映射到来源文档做元数据预过滤，再用字符 n-gram TF-IDF 余弦相似度排序，过滤低于阈值的片段和模板化导语。
3. **有界工具调用**：工具复用 `chatseu.tools` 的参数模型与 handler；观测结果统一编码为 `ok` / `empty_result` / `invalid_param` / `need_clarification` / `duplicate_call` / `tool_not_allowed` 等，供前端展示和后续评测。
4. **防死循环**：单次请求最多 3 步工具调用；对 `工具名 + 规范化参数` 计算 MD5 指纹，重复调用直接拦截并把错误回灌给模型，引导其基于已有结果回答或澄清。
5. **本地回退**：未配置 Key 或 DeepSeek 在产生输出前失败时，自动切换到本地规则 + 抽取式回答，保证 Demo 始终可用。
6. **前端**：原生 HTML / CSS / JS，无构建步骤和外部 CDN；自实现安全 Markdown 渲染（先转义再渲染），支持内联引用芯片定位、工具卡片、流式光标、停止生成与明暗主题。

## 对齐实验

### 数据与边界

- 面向 `Qwen/Qwen3-4B-Instruct-2507`（revision `cdbee75f17c01a7cc42f958dc650907174af0554`）。
- 生成 240 条 SFT、100 条冻结评测和 80 条偏好标注 prompt：

```bash
python scripts/build_data.py --size 240 --eval-size 100 --preference-size 80 \
  --seed 42 --force --output data/processed/seu_official_v3
```

- 事实样本引用 `data/sources/manifest.yaml` 中已核验的东南大学官方页面快照，并保存来源 URL、抓取日期与文本快照。
- 由于没有真实校园 API，所有课表、成绩、校历查询结果和空教室结果均为明确标记的 `synthetic_mock`。
- 训练数据不包含真实个人信息或访问凭据。

### SFT / DPO / GRPO

- **SFT**：4-bit NF4 QLoRA，assistant-only loss（prompt / system / tool token mask 为 `-100`）。当前推荐配置为 `configs/sft-official-v6.yaml`。
- **DPO**：从 SFT adapter 继续训练，使用人工/规则偏好对，`beta=0.1`；偏好对要求 chosen / rejected 共享相同前缀，只在决策步不同。
- **GRPO**：仅用于带唯一或有限正确答案的工具调用任务，奖励包含 JSON 可解析、工具名正确、参数匹配、结果后答案正确，并对重复调用、未知工具、伪造结果和缺参进行惩罚。
- 版本演进：v3 补齐工具调用后的运行时格式结果与最终回答；v4 让训练 tokenizer 注入与 Agent 推理一致的 system evidence 和 tool schemas；v6 新增版本化 `route_v2` 路由协议；v7 硬负样本实验发生退化，保留作为失败对照。

### 冻结评测结果

在修正后的同一 100 题冻结标签上，v6 的 intent / tool / argument / citation / fact / refusal precision / recall 分别为 `0.96 / 1.00 / 1.00 / 0.97 / 0.94 / 1.00 / 1.00`；100 题均为 `ok`，无二次工具调用。原始生成报告与逐题记录未随仓库提交，可参考 [docs](docs) 中的实验复盘。

### 远程训练环境

模型权重、LoRA adapter 与训练缓存不提交到 Git。GPU 命令在远程 A6000 服务器执行，运行前按实际环境设置：

```bash
export CUDA_VISIBLE_DEVICES=<gpu-index>
export HF_HUB_CACHE=<hf-cache-dir>
export HF_HUB_OFFLINE=1
export PYTHON_BIN=<venv-python>
```

一键 smoke（固定 8 条 SFT 数据、各 2 个训练 step，仅验证全链路，不代表准确率提升）：

```bash
bash scripts/run_pipeline.sh smoke
```

也可分别运行 `prepare`、`sft`、`preferences`、`dpo`、`grpo`、`evaluate`。

## 项目结构

```text
.
├── apps/
│   ├── web_demo.py          # 校园问答 Web Demo 启动器
│   ├── annotation.py        # Gradio 偏好标注
│   └── demo.py              # Gradio 检查点对比
├── configs/                 # SFT / DPO / GRPO 配置
├── data/sources/            # 公开资料快照与 manifest
├── docs/
│   ├── assets/              # README 界面截图
│   ├── agent-ai-harness-guide.docx # Agent / AI / Harness 面试速记手册（15 页文字版）
│   ├── agent-ai-harness-guide-full.docx # 完整技术手册（57 页，46 段关键源码）
│   ├── backend-tech-stack.md # 后端技术栈实现说明（缓存/限流/幂等/恢复/Outbox）
│   └── ...                  # 实操复盘、面试复盘、调参指南
├── scripts/                 # 数据生成、训练、评测、流水线脚本
├── src/chatseu/
│   ├── demo/                # Demo 引擎、FastAPI/SSE 服务与静态前端
│   │   └── infra/           # 缓存、限流、SQLite 持久化、幂等/任务/Outbox 服务
│   ├── agent/               # 有界 Agent 状态机
│   ├── retrieval/           # 文档切分与 TF-IDF 检索
│   ├── tools/               # 合成校园工具与注册表
│   ├── data/                # 数据构造与校验
│   ├── training/            # SFT / DPO / GRPO
│   ├── evaluation/          # 指标与报告
│   └── serving/             # 原 FastAPI + SSE 服务
├── tests/                   # 单元测试（含 tests/demo）
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

## 测试

```bash
python -m pip install -e ".[dev,app]"

# Demo 相关：路由、参数抽取、本地回答、DeepSeek 协议链路、SSE 接口
# 以及缓存/限流/幂等/持久化/恢复/Outbox 后端基础设施测试
python -m pytest tests/demo -q

# 全量单元测试（不需要 GPU）
python -m pytest -q
```

其他本地服务：

```bash
uvicorn chatseu.serving.api:app --host 0.0.0.0 --port 8000
python apps/annotation.py   # 偏好标注 UI
python apps/demo.py         # Base / SFT / DPO 对比 UI
```

## 文档

- [Agent / AI / Harness 面试速记手册（Word，15 页文字速记版，含少量关键代码锚点）](docs/agent-ai-harness-guide.docx)
- [Agent / AI / Harness 技术知识手册（Word，57 页完整版，含 46 段关键源码片段）](docs/agent-ai-harness-guide-full.docx)
- [后端技术栈实现说明：缓存/限流/MD5 幂等/持久化/恢复/Outbox](docs/backend-tech-stack.md)
- [面试复盘与追问](docs/interview-guide.txt)
- [2026-08-25 训练与评测实操记录](docs/2026-08-25-ChatSEU干了什么.txt)
- [2026-08-27 DPO 实验记录](docs/2026-08-27-ChatSEU干了什么.txt)
- [手动训练与调参操作指南](docs/手动训练调参操作指南.txt)
