# ChatSEU 后端技术栈实现说明

这份文档对应「实习问答准备 / 实习问答八股」里的后端问题：并发、查表、限流、数据不一致、持久化、恢复、缓存、幂等、消息队列。目标是把这些名词落到 **ChatSEU 校园问答 Demo** 的可运行代码里，面试时能直接打开源码讲清楚。

> 先说边界，避免面试时说过头：
>
> - **本地默认运行**：`FastAPI + SQLite WAL + 线程内 TTL/LRU 缓存 + 本地滑动窗口限流 + SQLite 事务 Outbox`，不依赖任何外部服务，`python apps/web_demo.py` 直接可跑。
> - **可选适配器**：`REDIS_URL` 配置后启用真实 Redis 缓存 / Redis ZSET Lua 限流；`KAFKA_BOOTSTRAP_SERVERS` 配置且安装 `kafka-python` 后启用 Kafka Outbox 发布。本地没有启动 Redis / Kafka / MySQL 服务时，自动回退到本地实现。
> - **SQLite 与 MySQL 的关系**：Demo 用 SQLite WAL 作为关系型数据库的本地替身，表结构、索引、参数化 SQL、事务和幂等唯一约束都按 MySQL 的思路写；没有声称已经部署 MySQL 集群。面试时表述为“本地用 SQLite WAL 模拟 MySQL 的持久化与查表，生产可平移为 MySQL”。

## 1. 一张表看懂对应关系

| 面试问题 | 机制 | 本地默认实现 | 可选生产适配 | 源码位置 |
| --- | --- | --- | --- | --- |
| 查表、持久化 | 关系型表 + 索引 + 参数化 SQL | SQLite WAL（sessions/messages/audit/requests/tasks/outbox） | 可替换 MySQL | `src/chatseu/demo/infra/storage.py` |
| 并发控制 | 有界信号量 + DB 事务 + 写锁 | `threading.BoundedSemaphore` + SQLite `BEGIN IMMEDIATE` | 多实例换 Redis 分布式锁 | `src/chatseu/demo/infra/service.py`、`storage.py` |
| 限流 | 滑动窗口 | `LocalRateLimiter`（每 key 时间戳队列） | Redis ZSET + Lua 原子脚本 | `src/chatseu/demo/infra/cache.py` |
| 防重 / 幂等 | MD5 指纹 + TTL + 唯一约束 | `md5(user_id\|session_id\|intent\|core_params\|normalized_message)` | Redis `SETNX` + TTL | `service.py`、`storage.py`、`server.py` |
| 防止重复工具调用 | 工具名 + 参数 MD5 指纹 | DeepSeek tool loop 内 `blocked` 集合 | 可下沉到 Redis | `src/chatseu/demo/engine.py` |
| 缓存 | TTL + LRU + cache-aside | `TTLCache` | `RedisCache`（JSON + TTL） | `src/chatseu/demo/infra/cache.py`、`engine.py` |
| 缓存击穿 | single-flight 互斥加载 | 每 key `threading.Lock` 双重检查 | Redis `SET NX` 锁 | `cache.py` |
| 缓存穿透 | 空结果负缓存 | RAG 检索结果 `[]` 也写缓存（TTL 内不再查） | 可加布隆过滤器 | `engine.py:select_evidence` |
| 长任务 / 断点恢复 | checkpoint + 心跳 + 启动扫描 | `qa_tasks` 存 `partial_answer/events_json/heartbeat_at` | Redis 快照 / MySQL 任务表 | `storage.py`、`server.py`、`service.py` |
| 数据不一致 / 双写 | 事务 Outbox + 版本化缓存 key | 同事务写消息、审计、任务、Outbox | Kafka Producer | `storage.py:save_completion`、`service.py:dispatch_outbox_once` |
| 消息队列 | 事务 Outbox + 后台轮询 | `qa_outbox` 表 + 后台线程 | `KafkaOutboxPublisher` | `service.py`、`storage.py` |
| SSE 流式 / 连接管理 | FastAPI StreamingResponse + 事件类型 | `meta/citation/tool/token/notice/done/error` | 可接 Nginx/网关 | `server.py`、`static/app.js` |
| 会话历史 / 上下文 | 消息表 + 最近 N 轮裁剪 | `qa_messages` + `_clean_history` 保留最近 6 条 | 长期记忆向量库 | `storage.py`、`engine.py` |
| 异常兜底 | 错误枚举 + 降级 | 工具观察码 + DeepSeek 失败回退本地 RAG | 熔断/告警 | `engine.py`、`server.py` |

## 2. 关系型持久化、查表与索引

**源码**：`src/chatseu/demo/infra/storage.py`

Demo 默认状态库是 `data/demo_state.sqlite3`（已被 `.gitignore` 的 `/data/*` 忽略），可用 `CHATSEU_STATE_DB` 改路径。`SQLiteStore` 做了这些事：

- 连接配置：`PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL`、`PRAGMA busy_timeout=5000`、`PRAGMA foreign_keys=ON`，文件库每个线程独立连接，写操作使用 `BEGIN IMMEDIATE` 和进程内 `RLock` 串行化。
- 六张表：
  - `qa_sessions`：会话主表（user_id、title、时间）。
  - `qa_messages`：每条 user / assistant 消息，带 `request_id`、route、mode、model、latency_ms；索引 `idx_qa_messages_session(session_id, id)` 用于“按会话查历史消息”。
  - `qa_tool_audit`：工具调用审计表，记录 tool_name、arguments_json、result_json、observation、ok、created_at；索引 `idx_qa_tool_audit_request(request_id)` 和 `idx_qa_tool_audit_tool_time(tool_name, created_at)` 对应“按请求追踪”和“按工具 + 时间查表”。
  - `qa_requests`：请求幂等表，`request_id` 主键、`idempotency_key` 唯一、`fingerprint` MD5、状态、`response_json`、`events_json`、`expires_at`；索引 `idx_qa_requests_idem`、`idx_qa_requests_expires`。
  - `qa_tasks`：长任务/checkpoint 表，状态 `running/completed/failed/interrupted`，`partial_answer`、`events_json`、`heartbeat_at`。
  - `qa_outbox`：事务 Outbox 事件表，状态 `pending/published`、`attempts`、`last_error`、`published_at`。
- 查表接口：
  - `GET /api/audit?limit=20&tool=query_grades&request_id=...&session_id=...`
  - `GET /api/sessions`、`GET /api/sessions/{session_id}`
  - `GET /api/tasks/{task_id}`
  - `GET /api/system`：返回表行数、pending outbox、任务状态分布、缓存统计等。
- 所有 SQL 都使用 `?` 占位符参数化（`storage.py` 的 `query_audit` 通过白名单字段拼接 `WHERE`，值全部参数化），避免 SQL 注入。查询只选择需要的列，不写 `SELECT *`（除内部少量按主键取整行）。
- 慢查询/索引优化思路：时间 + 工具联合索引把区分度最高的 `tool_name` 放左侧；受限的 `limit` 先限制结果集；`qa_requests.expires_at` 用于定期清理过期幂等记录（`acquire_request` 每次先 `DELETE FROM qa_requests WHERE expires_at < now`）。

对应八股里的 SQL 优化点：联合索引最左前缀、避免 `select *`、小结果集驱动、参数化查询。

## 3. 并发控制

**源码**：`src/chatseu/demo/infra/service.py`（`try_acquire_slot` / `release_slot`）、`src/chatseu/demo/server.py`（`/api/chat`、`/api/chat/stream`）

- 有界并发：`BackendService` 内部用 `threading.BoundedSemaphore(max_concurrent)`，默认 `CHATSEU_MAX_CONCURRENT=8`。请求取得幂等锁后尝试 `acquire(blocking=False)`，拿不到槽位直接返回 `503` 和 `Retry-After: 1`，并在 `finally` / SSE `GeneratorExit` 中释放，避免慢客户端长期占用。
- 数据库写入并发：SQLite WAL 允许读写并发，写事务 `BEGIN IMMEDIATE` 抢写锁；`SQLiteStore._write` 在进程内用 `RLock` 串行化写操作，`busy_timeout=5000` 兜底跨进程锁等待。
- 缓存击穿并发：`TTLCache.get_or_set` 对每个 key 维护 `threading.Lock`，第一次未命中后只有一个线程回源，其他线程等待第二次检查，避免热点 key 失效瞬间同时打满检索/下游。
- 工具调用防循环（已有）：`engine.py` 的 DeepSeek tool loop 对 `工具名 + 规范化参数` 计算 MD5，同一响应内重复指纹直接返回 `DUPLICATE_CALL`，并限制 `max_tool_steps`。

多实例部署时，信号量需要换成 Redis 分布式信号量或网关限流；本地 Demo 用线程信号量演示边界。

## 4. 限流

**源码**：`src/chatseu/demo/infra/cache.py`

- 本地实现：`LocalRateLimiter.allow(key, limit, window)`，每个客户端维护 `deque` 时间戳，先淘汰窗口外请求，再判断是否达到 `limit`；达到则返回 `allowed=False` 和 `retry_after`，不记录被拒请求。默认 `30 次 / 60 秒`，由 `CHATSEU_RATE_LIMIT` / `CHATSEU_RATE_WINDOW` 配置。
- Redis 实现：`RedisRateLimiter` 使用 ZSET 存请求成员和分数，Lua 脚本 `REDIS_SLIDING_WINDOW_LUA` 把 `ZREMRANGEBYSCORE + ZCARD + ZADD + PEXPIRE` 合成一个原子操作；时间戳由 Redis 传入的毫秒值决定，避免客户端时钟不一致。
- 接入方式：`server.py` 的 `_check_rate` 在所有 chat 请求前执行，响应头带 `X-RateLimit-Limit / X-RateLimit-Remaining / X-RateLimit-Reset`；触发限流返回 `429` + `Retry-After`。
- 客户端 key：优先 `X-Client-Id`，其次 `X-User-Id`，最后 `client.host`；前端 `app.js` 用 localStorage 持久化 `chatseu-client-id`。

可继续扩展（当前未实现）：热点 key 分片、令牌桶允许突发、Sentinel 熔断降级。

## 5. MD5 幂等、防重复提交与数据一致性

**源码**：`src/chatseu/demo/infra/service.py`（`fingerprint`、`begin_request`）、`src/chatseu/demo/infra/storage.py`（`acquire_request`）、`src/chatseu/demo/server.py`（`_identity`、`/api/chat`、`/api/chat/stream`）、`src/chatseu/demo/static/app.js`

- 前端：每次发送生成 `requestId`，请求头带 `X-Client-Id / X-User-Id / X-Session-Id / X-Request-Id / X-Idempotency-Key`；`state.streaming` 同步置位防止重复点击，停止按钮有 250ms 防抖窗口，避免双击“发送 → 立即停止”。新对话会生成新的 `sessionId`。
- 后端指纹：`fingerprint = md5(user_id | session_id | intent | core_params | normalize(message))`。`normalize` 做去首尾空格、合并空白、转小写；不把时间戳、UI 随机数放进指纹，TTL 用 `expires_at` 单独控制，这样重试可以命中同一条幂等记录，而不会因为时间变化产生新指纹。
- 幂等判定（`storage.acquire_request`）：
  - 先清理 `expires_at < now` 的过期记录；
  - 同一个 `X-Request-Id` 或同一个非空 `X-Idempotency-Key` 命中已有记录时：
    - 指纹不同 → `409 conflict`（同一个幂等键被不同请求内容占用）；
    - 状态 `running` → `409`“相同请求正在处理中，请勿重复提交”；
    - 状态 `completed` → 直接重放已存 `response_json` / `events_json`，返回头 `X-Idempotent-Replay: true`；
    - 状态 `failed/interrupted` → 同指纹允许重试，新建 task 重新跑。
  - 未命中则在同一个事务里写 `qa_requests`、`qa_tasks`、`qa_sessions`、`qa_messages`（user 消息）。
- 为什么是 MD5：指纹只用于去重索引，不用于加密安全；计算快、定长。安全敏感场景可用 SHA-256 + 盐。
- 与“幂等键怎么设计”的对应：`Hash(user_id + session_id + 意图标识 + 核心业务参数 + 时间窗口 TTL)`——时间窗口由 `expires_at` 实现，不放进哈希内容。
- 参数变化时：同一幂等键不同意图/消息 → 指纹变化 → `409`；不同请求 ID 则视为新任务。前端新对话换 `sessionId`，避免把上一会话的幂等记录串到新会话。

## 6. 持久化、长任务 checkpoint 与恢复

**源码**：`src/chatseu/demo/infra/storage.py`（`qa_tasks`、`checkpoint_task`、`recover_stale_tasks`、`save_interrupt`）、`src/chatseu/demo/infra/service.py`（`checkpoint_stream`、`interrupt_stream`、`recover_on_startup`）、`src/chatseu/demo/server.py`（SSE generator）

- 请求开始就在 `qa_tasks` 写入 `running` 状态，`heartbeat_at` 记录心跳。
- SSE 生成器边输出边 checkpoint：每遇到 `tool` / `citation` 事件立即写一次 `partial_answer + events_json`，每 `CHATSEU_CHECKPOINT_EVERY` 个 token 事件（默认 8）写一次；`GET /api/tasks/{task_id}` 可查询任务状态和已保存事件。
- 客户端中途断开（`GeneratorExit`）：`interrupt_stream` 把任务标记为 `interrupted`、错误 `client_disconnected`，保留已生成的 `partial_answer` 和事件，方便重连后展示或人工恢复。
- 进程重启恢复：`create_app` 与后台任务启动时调用 `recover_on_startup()` → `recover_stale_tasks(stale_after=0)`，把所有遗留 `running` 任务及对应 `qa_requests` 标为 `interrupted`（`recovered_after_restart`），保留 `partial_answer`、`events_json`。之后用相同 `X-Request-Id / Idempotency-Key` 重试会进入重试分支重新运行。
- 对应八股“每次大模型决策完成或 tool call 执行前后打一个 checkpoint，重启后扫描 running 且心跳超时任务”：本 Demo 用 SQLite 任务表做轻量实现，后台 Outbox 线程也承担周期扫描；生产可把 `qa_tasks` 换成 Redis 快照 + MySQL 任务表。
- 测试覆盖：`tests/demo/test_infra.py::test_sqlite_persistence_checkpoint_and_restart_recovery`。

## 7. 缓存与缓存经典问题

**源码**：`src/chatseu/demo/infra/cache.py`、`src/chatseu/demo/engine.py`

- `TTLCache`：`OrderedDict` 保存 `(expires_at, value)`，`get` 命中时 `move_to_end`（LRU），过期惰性淘汰；超过 `max_entries` 淘汰最旧项；`stats()` 返回 hits/misses/sets/evictions/expired/singleflight_loads/singleflight_waits。
- **cache-aside**：`DemoEngine.select_evidence` 先查缓存，未命中执行 `_select_evidence_uncached`（主题预过滤 + TF-IDF）再回填；缓存 key 带知识库清单版本 `rag:{manifest mtime_ns}:{manifest size}:{k}:{query}`。清单文件变化后 key 自动变化，旧缓存自然失效，避免“改完知识库还读旧缓存”的双写不一致。
- **防击穿**：`TTLCache.get_or_set` 单 key 单飞锁；并发 8 个线程只回源 1 次（测试 `test_ttl_cache_single_flight_loads_once_under_concurrency`）。
- **防穿透**：RAG 空结果缓存为 `[]`（`[] is not None`），同一问题 TTL 内不会反复查空；没有引入布隆过滤器，因为本地语料很小。
- **雪崩/降级**：当前 TTL 固定 `CHATSEU_CACHE_TTL=60`；生产可加 TTL 随机偏移、熔断降级，Demo 没有把这部分做成复杂实现，面试时如实说“做了单飞防击穿和版本 key，雪崩用 TTL 随机化是可扩展项”。
- 可选 Redis：`RedisCache` 使用 `set key json EX ttl`，`get_or_set` 用 `SET lock_key token NX EX 10` 做分布式单飞，释放用比较 token 的 Lua 脚本（避免误删别人的锁）。`create_cache_layer(REDIS_URL)` 连接失败自动回退本地并记录 `fallback_reason`。
- 缓存统计：`GET /api/system` 的 `cache` 字段，前端状态栏/接口可直接观察命中。

## 8. 消息队列与事务 Outbox（Kafka 思路）

**源码**：`src/chatseu/demo/infra/storage.py`（`qa_outbox`、`_enqueue_outbox`、`outbox_pending`、`outbox_mark_published/failed`）、`src/chatseu/demo/infra/service.py`（`dispatch_outbox_once`、`_outbox_loop`、`KafkaOutboxPublisher`）

- 为什么要 Outbox：一次请求完成需要同时更新 `qa_requests`（completed）、`qa_tasks`、`qa_messages`、`qa_tool_audit`，并发出“回答完成”事件。如果先写 DB 再直接发 Kafka，可能 DB 成功而 Kafka 失败（数据不一致），或反过来。这里在 **同一个 SQLite 事务**里写入业务表和 `qa_outbox`，事件发送变成后续可重试的异步步骤。
- 本地实现：`BackendService.start_background()` 启动守护线程 `chatseu-outbox-dispatcher`，用 `Event.wait(interval)` 轮询 `qa_outbox` pending 事件，调用 publisher（默认记录日志），成功 `published`，失败 `attempts+1`、`last_error` 保留 pending，下一轮重试。`POST /api/outbox/dispatch` 可手动触发（测试和演示用）。
- 可选 Kafka：设置 `KAFKA_BOOTSTRAP_SERVERS` 且安装 `kafka-python` 时，`build_outbox_publisher()` 构造 `KafkaOutboxPublisher`，把 `{"id","type","created_at","payload"}` 发到 `KAFKA_TOPIC`（默认 `chatseu.events`）。Kafka 不可用自动回退 `local-log-outbox`。
- 重复消费：Kafka 至少一次投递可能重复，消费者应以 `payload.request_id` / 事件 `id` 做幂等（本 Demo 的事件已携带 request_id；`qa_outbox.id` 单调递增）。消息积压时可以扩消费者 / 限流 / 非核心事件降级，属于生产部署扩展。
- 与八股“为什么不直接上 RabbitMQ/Kafka”的衔接：Demo 任务小、单机可运行，先做事务 Outbox + 后台线程；多实例时再把 `dispatch_outbox_once` 替换为 Kafka 消费组，业务代码不需要改。

## 9. 可观测性与接口

启动后可直接查看：

| 接口 | 作用 |
| --- | --- |
| `GET /api/system` | 存储驱动/WAL/表行数、缓存命中、限流配置、并发槽位、Outbox pending、启动恢复数量 |
| `GET /api/audit` | 工具调用审计（支持 `tool`、`request_id`、`session_id`、`limit`） |
| `GET /api/sessions` / `GET /api/sessions/{id}` | 会话列表与历史消息（查表） |
| `GET /api/tasks/{id}` | 任务状态、partial_answer、已保存事件数 |
| `POST /api/outbox/dispatch` | 手动派发 Outbox（本地演示/测试） |
| `POST /api/chat` / `/api/chat/stream` | 返回 `X-Request-Id`、`X-RateLimit-*`，重复请求返回 `X-Idempotent-Replay: true` |

示例（PowerShell / curl）：

```bash
python apps/web_demo.py
curl http://127.0.0.1:8765/api/system

curl -X POST http://127.0.0.1:8765/api/chat \
  -H "Content-Type: application/json" \
  -H "X-User-Id: demo-user" \
  -H "X-Session-Id: s1" \
  -H "X-Request-Id: req-1" \
  -H "X-Idempotency-Key: idem-1" \
  -d '{"message":"查一下我 2026-fall 的成绩"}'

curl "http://127.0.0.1:8765/api/audit?tool=query_grades"
```

## 10. 配置项（`.env` / 环境变量）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CHATSEU_STATE_DB` | `data/demo_state.sqlite3` | SQLite 状态库路径，测试/临时可用 `:memory:` |
| `REDIS_URL` | 空 | 配置后尝试真实 Redis；失败自动回退本地 |
| `CHATSEU_RATE_LIMIT` / `CHATSEU_RATE_WINDOW` | `30` / `60` | 每客户端滑动窗口限流 |
| `CHATSEU_MAX_CONCURRENT` | `8` | 并发 chat 槽位 |
| `CHATSEU_IDEMPOTENCY_TTL` | `300` | 幂等记录/重放 TTL（秒） |
| `CHATSEU_CACHE_TTL` / `CHATSEU_CACHE_MAX_ENTRIES` | `60` / `256` | TTL/LRU 缓存 |
| `CHATSEU_TASK_STALE_AFTER` | `300` | 任务心跳过期阈值（秒） |
| `CHATSEU_OUTBOX_POLL_INTERVAL` | `1.0` | Outbox 后台轮询间隔（秒） |
| `CHATSEU_CHECKPOINT_EVERY` | `8` | 每多少个 token 事件写一次 checkpoint |
| `KAFKA_BOOTSTRAP_SERVERS` / `KAFKA_TOPIC` | 空 / `chatseu.events` | 可选 Kafka Outbox 发布 |

## 11. 测试与验证位置

```bash
python -m pytest tests/demo -q
```

- `tests/demo/test_infra.py`：
  - TTL/LRU 淘汰与过期
  - 并发 single-flight（8 线程只回源 1 次）
  - 滑动窗口限流 + 窗口回填
  - RedisCache / RedisRateLimiter 适配器（FakeRedis 验证 JSON TTL 与 Lua 参数）
  - SQLite 持久化、checkpoint、模拟重启恢复
  - MD5 幂等：started / in_flight / conflict / replay
  - 完成事务写入消息、工具审计、Outbox，并派发
  - RAG 检索缓存版本化与 manifest 变更失效
- `tests/demo/test_demo_server.py`：
  - `/api/system`、`/api/audit`、`/api/sessions`、`/api/tasks`、Outbox 派发
  - `X-Request-Id` / `X-Idempotency-Key` 重放、指纹冲突 409
  - 限流 429 + 响应头
  - 并发上限 503 + 槽位释放
  - SSE 流式完成后的任务与审计持久化

## 12. 面试口径示例

**问：你项目里用了 Redis / MySQL / Kafka 吗？**
> 本地 Demo 为了零依赖可运行，默认用 SQLite WAL 做关系型持久化、线程内 TTL/LRU 缓存和本地滑动窗口限流；同时写了可选的 Redis 适配器（缓存 + ZSET Lua 限流）和 Kafka Outbox Publisher。配置 `REDIS_URL` / `KAFKA_BOOTSTRAP_SERVERS` 会在连接可用时切换真实服务，失败自动回退。核心不是背中间件名字，而是把幂等、事务 Outbox、single-flight、checkpoint 恢复这些模式落到代码里。

**问：用户连点两次发送怎么防重？**
> 前端同步置 `state.streaming`、停止按钮 250ms 防抖，每次生成 requestId；后端把 user_id、session_id、路由意图、规范化消息做 MD5 指纹，写入带唯一约束的 `qa_requests` 表并带 TTL。同一 requestId / Idempotency-Key 命中 completed 就重放 `response_json/events_json`，命中 running 返回 409 提示正在处理，指纹不同返回冲突 409。源码在 `service.py:fingerprint`、`storage.py:acquire_request`、`server.py:_identity`。

**问：缓存击穿和双写不一致怎么办？**
> 击穿用 per-key single-flight 锁，失败只回源一次；知识库缓存 key 带 manifest 版本，文件修改后 key 自动变化避免旧缓存；完成事件用事务 Outbox 与业务写入同事务，后台线程异步派发，失败保留 pending 重试；工具返回结果在完成事务里一并写审计表。源码在 `cache.py`、`engine.py:select_evidence`、`storage.py:save_completion`、`service.py:dispatch_outbox_once`。

**问：长任务中途断开/服务重启怎么办？**
> SSE 生成器在 tool/citation 和每 N 个 token 后把 partial_answer 与事件 JSON 写入 `qa_tasks` 并更新 heartbeat；客户端断开捕获 `GeneratorExit` 标 interrupted 并保留部分结果；启动时扫描遗留 running 任务标 interrupted，同幂等键重试可重新执行。源码在 `server.py` 的 `generate()`、`storage.py:checkpoint_task/recover_stale_tasks`。
