# HANDOFF — 工单 2025 语义相似度因子

## 交付物清单

| 项 | 位置 | 状态 |
| --- | --- | --- |
| 因子函数 | app/semantic/scoring.py、app/semantic/mapping.py | 完成 |
| 向量网关（S5-GW 对接点 + 确定性桩） | app/semantic/gateway.py | 完成 |
| 向量缓存与重算任务 | app/semantic/cache.py、events.py、backfill.py | 完成 |
| 证据（字段/更新时间/关键词） | app/semantic/scoring.py 的 Evidence | 完成 |
| 迁移 | migrations/versions/0001_semantic_factor.py、0002_vector_nullable.py | 完成 |
| HTTP 接口 | app/main.py | 完成 |
| 测试 | tests/（102 条） | 全绿 |
| 基准 | app/semantic/bench.py + docs/checks/bench.log | PASS |
| 证据日志 | docs/checks/*.log | 6 份齐 |

## 验收标准对照

### AC1 映射函数在阈值两端与中间点正确

- 入口/输入：`similarity_to_score(cosine, low, high)`，默认 low=0.30、high=0.85，或 `SemanticConfig` 自定义。
- 操作：`python -m tools.evidence_map_boundaries`（闭区间：cos ≤ low 记 0、cos ≥ high 记 1（端点走线性分支恰为 0/1），(low, high) 线性；输出 0.299999/0.30/0.85/0.850001 的分支判定）。
- 预期与实测：0.29 -> 0、0.30 -> 0（linear 分支，端点值恰为 0）、0.575 -> 0.5、0.85 -> 1（linear 分支）、0.86 -> 1；0.31 -> 0.018182；
  自定义 0.50/0.90 时 0.50 -> 0、0.70 -> 0.5、0.90 -> 1；环境变量覆盖后 0.50 -> 0.5。
- 证据：docs/checks/map-boundaries.log；单测 tests/test_mapping.py（17 条，含边界、端点分支、单调、非法阈值、NaN）。

### AC2 企业简介变更后向量被重算

- 入口/输入：`update_company_intro(session, company_id, intro, bus, now)` 发布 CompanyTextChanged，
  订阅者 `CompanyVectorRecomputeHandler` 调用 `recompute_company_vector`。
- 操作：`python -m tools.evidence_recompute`。
- 预期与实测：初始 status=miss，computed_at=2026-11-01T09:00:00+00:00；改简介后 status=recomputed，
  hash 1f18bb6ae87ca514 -> 54d92afa083f7f2f，computed_at=2026-11-02T09:00:00+00:00，field_updated_at 为新时间戳；
  再次发布同一文本 status=unchanged 且网关调用次数不增（保持 2 次）。
- 证据：docs/checks/recompute.log；单测 tests/test_events.py、tests/test_cache.py。

### AC3 证据包含字段名、更新时间与共同关键词

- 入口/输入：`Evidence.as_dict()` -> `{"field", "updated_at", "updated_at_precision", "updated_at_source", "keywords"}`；
  长文本被截断时额外含 `text_truncated=true`、`original_chars`，二元组超 20000 时额外含 `truncated_bigrams=true`。
- 操作：`python -m pytest -q tests/test_evidence.py`。
- 预期与实测：field 只取 company.intro 或 supply_item.description（能力卡一句话定位只拼进向量文本，
  不作为字段名）；updated_at 截断到分钟并转 UTC（如 2026-12-01T16:05:00Z），另带 updated_at_precision=minute
  与 updated_at_source，库内列保留原始微秒；keywords 为 1–3 个非空字符串，且每个都同时出现在需求文本与
  候选文本中；结果与证据均不含向量。关键词入口先做 NFKC 归一化，文本上限默认 4000 字符
  （SEM_MAX_TEXT_CHARS，256–20000），二元组去重后最多 20000 个，超长输入不会拖垮服务。
- 异常状态：候选向量为 NULL 时 score=0、cosine=0、evidence.reason=vector_missing，不抛异常；
  企业简介为空或供给描述为空时 score=0、reason=no_text_source。
- 证据：docs/checks/pytest.log；单测 tests/test_evidence.py、tests/test_keywords.py（含 40 万字符、
  emoji/零宽字符、二元组上限与正常短文本回归）。

### AC4 500 个候选的相似度计算本地 < 300 ms

- 入口/输入：`python -m app.semantic.bench --candidates 500 --repeats 30 --warmup 3`。
- 操作：写入 500 条虚构供给及缓存向量，预热 3 轮，计时 30 轮完整打分。
- 预期与实测：candidates=500、results=500，p50=137.257 ms、p95=173.517 ms、min=101.826 ms、
  max=195.255 ms，预算 300 ms，result=PASS，退出码 0。
- 证据：docs/checks/bench.log（含机器：i9-13900HX / 24 核 32 线程 / 31.7 GB，热缓存）；
  单测 tests/test_bench.py 断言 p50 与 p95 均低于 300 ms。

## 关键实现位置

- 映射：app/semantic/mapping.py:39 `similarity_to_score`，严格按 `< low -> 0、> high -> 1、[low, high] 线性`，线性段保留 6 位；:18 `mapping_branch` 标明分支。
- 缓存：app/semantic/cache.py:112 `ensure_company_vector`，键为 text_hash + field_used + model_version；
  命中只刷新 field_updated_at；:56 `company_text` 只接受非空简介，能力卡仅拼接文本；:32 `NoTextSourceError`
  刻意不继承 ValueError，调用方必须显式跳过。
- 事件：app/semantic/events.py:67 `update_company_intro` 在同一事务内发布事件并重算。
- 打分：app/semantic/scoring.py:141 `score_supply_candidates`，需求向量算一次，SQL 按余弦距离排序，
  只读回事实列，不读回向量；:199 `score_company_candidates` 对无简介候选返回 no_text_source。
- 补算：app/semantic/backfill.py:53 `plan_backfill` 标出 missing / stale（向量为 NULL 也标记 stale），
  并显式捕获 NoTextSourceError 计入 skipped_no_text；:86 `run_backfill` 返回 scanned / recomputed /
  skipped_stale / skipped_no_text / failed；:134 为 CLI，输出单行 JSON。
- 关键词：app/semantic/keywords.py:143 `shared_keyword_evidence`，:184 `shared_keywords` 为其薄封装；
  入口 :86 `tokenize_with_meta` 先 NFKC 归一化，:50 `MAX_TEXT_CHARS`（默认 4000）截断文本，:29 `MAX_BIGRAMS`
  限制二元组；中文二元组 + 拉丁词（至少 2 字符），去停用词，按整词求交集、计数降序、同分按词元字典序，取最多 3 个。

## 自决事项

1. 映射严格对齐原文：cos ≤ low 记 0、cos ≥ high 记 1（端点恰为 0/1），中间 (low, high) 线性，中点 0.575 恰为 0.5；正文与 README 均写明。
2. 单轨测试：只连一套测试库（SEM_TEST_DATABASE_URL），会话级重建本单表，不用内存库模拟 pgvector。
3. 关键词不用 jieba：中文按字符二元组 + 拉丁词切分，纯标准库实现，避免引入重依赖；只做整词交集，
   重叠排序按「双方出现次数之和、词元字典序」确定，避免子串误命中与顺序抖动。
4. 基准返回全部 500 条并逐条生成证据，取真实最坏路径；热缓存、预热 3 轮后计时，p50/p95 同时报告。
5. 基准写入 1 条与需求完全相同的虚构条目，用于验证映射顶部（cosine 1.0 -> 1.0）与排序；
   其余条目为负载，随机桩向量使分数集中在低段，基准只用于时延，不用于语义质量结论。
6. 500 条规模不加向量索引：顺序扫描已满足预算，避免过早引入索引维护成本。
7. 关键词入口加输入边界而不改算法：NFKC 归一化，文本默认截断到 4000 字符（可配 256–20000），
   二元组去重后最多 20000 个；截断只影响证据解释字段，映射、停用词与整词交集语义不变。
8. 补算失败策略：无简介企业计 skipped_no_text 并继续，单条其他异常计 failed 并继续，批量任务不因单条
   候选失败而中断；整批无文本时 CLI 仍退出 0 并输出 recomputed=0，便于调度器按退出码判断任务本身是否执行成功。

## 未覆盖项与后续对接

- 真实 S5-GW 网关未联调：只用确定性桩与 HttpEmbeddingGateway 的宽度/错误路径测试；接入时配置
  SEM_GATEWAY_URL 与 SEM_GATEWAY_KEY 即可，协议与错误处理已在 gateway.py 固化。
- AI 复核队列为接口桩：载荷结构与「必须人工确认、不对外发送」语义已实现，真实队列客户端待接。
- CRM 事件源未接：真实 CRM 需在简介编辑路径调用 update_company_intro 或发布同名事件。
- 夜间调度未接：补算 CLI 已可用，需由调度器每日触发。
- 未做真实模型质量评估（召回/排序效果），本单只交付因子、缓存、重算、证据与基准。

## 卫生与合规

- 测试与基准数据全部虚构，不含真实个人信息或企业信息。
- 密钥与连接串只从环境变量读取，仓库内无凭据。
- 因子只产出分数与证据，不计算金额、不对外发送。
