# 语义相似度打分因子（工单 2025）

会员空间平台的供需匹配因子：把需求条目的标题与描述向量化，与候选文本向量（供给条目描述，或
企业简介加能力卡一句话定位）在 PostgreSQL 16 + pgvector 中做余弦相似度，按可配置阈值映射为
0–1 分，并输出「所用字段 + 字段更新时间 + 最多 3 个共同关键词」的可解释证据。因子只产出分数与
证据，推荐结果进入 AI 复核队列由员工确认，不对外发送，不计算金额。

## 运行环境

- Python 3.11+（实测 3.11.9）
- PostgreSQL 16 + pgvector（实测 16.16 / 0.8.7，迁移会执行 CREATE EXTENSION IF NOT EXISTS vector）
- 依赖：SQLAlchemy 2、psycopg 3、pgvector、Alembic、FastAPI；测试另需 pytest、httpx

## 目录

```
app/semantic/          因子实现（映射、网关、缓存、事件、补算、打分、关键词、基准）
app/main.py            FastAPI 入口（/healthz 与 /api/v1/match/semantic/score）
migrations/            Alembic 迁移（版本 0001_semantic_factor、0002_vector_nullable）
tests/                 pytest 用例（102 条）
tools/                 三类证据脚本（映射边界、重算、补算）
docs/checks/           实测日志（pytest、bench、alembic 与三类证据）
```

## 安装

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
```

## 环境变量

| 变量 | 必填 | 默认 | 说明 |
| --- | --- | --- | --- |
| SEM_DATABASE_URL | 运行/迁移 | 无 | 业务库连接串，只从环境变量读取 |
| SEM_TEST_DATABASE_URL | 测试 | 无 | 测试库连接串；用例会重建本单四张表 |
| SEM_VECTOR_DIM | 否 | 1536 | 向量维度，建表与网关宽度校验共用 |
| SEM_SIM_LOW | 否 | 0.30 | 映射下阈值，可配 |
| SEM_SIM_HIGH | 否 | 0.85 | 映射上阈值，可配 |
| SEM_MODEL_VERSION | 否 | stub-sem-v1 | 模型版本，写入缓存行并参与缓存键 |
| SEM_GATEWAY_URL | 否 | 空 | 模型网关基址；为空时使用确定性桩 |
| SEM_GATEWAY_KEY | 否 | 空 | 模型网关密钥，仅环境变量 |
| SEM_MAX_TEXT_CHARS | 否 | 4000 | 关键词抽取的文本上限，范围 256–20000，超长先截断 |

阈值与维度在启动时校验：要求 0 <= low < high <= 1、8 <= dim <= 8192，非法配置直接报错；
SEM_MAX_TEXT_CHARS 要求 256–20000 的整数，非法值同样在导入时拒绝。

## 数据库迁移

```bash
python -m alembic upgrade head
```

预期输出含 `Running upgrade  -> 0001_semantic_factor` 与 `0001_semantic_factor -> 0002_vector_nullable`，
退出码 0；实测日志 `docs/checks/alembic-upgrade.log`。0002 允许缓存行的向量列为 NULL（计算前或计算失败的
真实状态），打分把该状态报为 vector_missing 而不是崩溃。
迁移创建 companies、supply_items、company_text_vectors、supply_text_vectors 四张表，每张表都带
id、org_id、site_id、created_at、created_by、updated_at、deleted_at 七个统一字段，缓存表对候选 id
建唯一约束，向量列宽由 SEM_VECTOR_DIM 决定。

## 测试

```bash
python -m pytest -q
```

测试库由 SEM_TEST_DATABASE_URL 指定，会话级夹具先删本单五张表（含 alembic_version）再升级到 head，
每条用例前 TRUNCATE 重置数据。实测结果：**102 passed, 1 warning in 162.40s**，退出码 0，
日志 `docs/checks/pytest.log`。覆盖映射边界、网关宽度与错误、缓存命中/未命中/重算、事件重算、
夜间补算、证据结构、pgvector 距离与统一字段、迁移、API、基准与复核队列；其中一条用例在 500 家
企业中混入 1 家无简介企业，验证补算批处理不中断；另有 40 万字符、emoji/零宽字符与 2 万二元组上限用例，因此整套耗时约 2.7 分钟。

## 基准

```bash
python -m app.semantic.bench --candidates 500 --repeats 30 --warmup 3
```

基准先写入 500 条虚构供给条目及其缓存向量（其中 1 条与需求文本完全相同），预热 3 轮后计时 30 轮，
每轮走真实打分路径：需求向量化一次、单条 SQL 按余弦距离排序、再为返回的 500 条结果生成证据。
实测 p50 = 137.257 ms、p95 = 173.517 ms、min = 101.826 ms、max = 195.255 ms，预算 300 ms，
结论 PASS，日志 `docs/checks/bench.log`（含机器信息与热缓存状态）。

## 证据脚本

```bash
python -m tools.evidence_map_boundaries   # AC1：阈值两端与中点，输出 docs/checks/map-boundaries.log
python -m tools.evidence_recompute        # AC2：简介变更后重算，输出 docs/checks/recompute.log
python -m tools.evidence_backfill         # 夜间补算计划与执行，输出 docs/checks/backfill.log
```

## HTTP 接口

```bash
python -m uvicorn app.main:app --port 8000   # 需要 SEM_DATABASE_URL
```

- `GET /healthz`：返回因子阈值、维度与模型版本。
- `POST /api/v1/match/semantic/score`：body `{"title": "...", "description": "...",
  "kind": "supply_item"|"company", "limit": 1..500}`，返回 factor、thresholds、count、results；
  results 只含 candidate_id、candidate_kind、cosine、score 与 evidence，不含向量本身。

## 设计要点

- **映射**：余弦 ≤ 0.30 记 0，≥ 0.85 记 1（端点走线性分支，值恰为 0 与 1）；
  0.30 < cos < 0.85 按 (cos - low) / (high - low) 线性映射并保留 6 位；
  阈值可由 SEM_SIM_LOW / SEM_SIM_HIGH 或构造参数覆盖。
- **缓存**：缓存键为文本哈希、所用字段与模型版本三者；命中只刷新字段更新时间，不调用网关；
  文本或字段变化才重新向量化。企业文本由简介构成，能力卡一句话定位只拼进向量文本，不作为字段名；
  简介为空则不产出该候选（reason=no_text_source），供给条目必须有描述。
- **事件重算**：CRM 修改企业简介时发布 CompanyTextChanged，订阅者在同一事务内重算缓存；
  文本未变则返回 unchanged 且不调用网关。
- **夜间补算**：plan_backfill 对比文本哈希、字段与模型版本，标出 missing / stale；
  run_backfill 只处理计划内候选，返回 scanned / recomputed / skipped_stale / skipped_no_text / failed；
  简介为空的企业计 skipped_no_text 后继续，单条其他异常计 failed 后继续，整批不会因一条候选失败而中断；
  健康语料重复运行不做任何网关调用。CLI 输出单行 JSON，全部候选无文本时退出码仍为 0。
- **证据**：字段名只取 company.intro 或 supply_item.description；更新时间截断到分钟并转 UTC
  （updated_at_precision=minute、updated_at_source 指向缓存表列），库内列保留完整精度；
  最多 3 个共同关键词（中文按字符二元组、拉丁词按连续字母数字切分，按整词求交集而非子串匹配，同分按词元字典序）。
  向量缺失时 score=0 且 reason=vector_missing；无文本源时 score=0 且 reason=no_text_source；
  向量只存在于缓存表，不进入结果、证据或日志。关键词入口先做 NFKC 归一化，文本超过
  SEM_MAX_TEXT_CHARS（默认 4000）时截断，二元组去重后最多保留 20000 个；发生截断时证据附加
  text_truncated=true、original_chars 与 truncated_bigrams，正常短文本不附加这些字段。
- **查询**：需求向量只算一次，候选排序在 PostgreSQL 内完成（ORDER BY 余弦距离），
  Python 只做映射与证据拼装，缓存表向量列不读回客户端。

## 与外部依赖的对接点

- **S5-GW 模型网关**：`HttpEmbeddingGateway` 约定 `POST {SEM_GATEWAY_URL}/embeddings`，请求体含
  model 与 input，响应 `data[].embedding` 按 index 排序，宽度必须等于 SEM_VECTOR_DIM；
  测试与默认为确定性桩，同样的输入产生同样的向量，不访问网络。
- **AI 复核队列**：`ReviewQueueStub` 生成 `{queue: "ai_review", requires_human_review: true, ...}` 载荷，
  不含向量；接入真实队列时替换该实现，接口保持 demand_id + 打分结果。
- **CRM 事件**：`CompanyTextChanged` 由 `update_company_intro` 在事务内发布；接入真实 CRM 时把
  编辑简介的写入路径改为调用该函数（或发布同名事件），事务边界不变。
- **夜间调度**：`python -m app.semantic.backfill --limit N` 读取 SEM_DATABASE_URL，交给调度器每日运行即可。

## 边界与取舍

- 测试数据全部虚构，不含真实个人信息或企业信息。
- 因子不计算金额，不直接对外发送，也不替员工做确认。
- 500 条规模下未加向量索引：顺序扫描已远低于预算，索引留待候选量增长后按数据量再评估。
- 只用本标准库依赖，不引入向境外发送数据的第三方 SDK。
