# REVIEW — 工单 2025 复核清单

复核只在干净 clone 上按下面命令逐条取证；所有命令均已在本机实测，预期值与正文、HANDOFF 一致。

## 0. 仓库与正文

1. 匿名 GET `api.github.com/repos/<owner>/clawhunt-2025-semantic-factor`，要求 200、private=false；
   匿名 GET 正文引用的 README、docs/checks/bench.log 与 app/semantic/scoring.py 均 200。
2. 远端 main 的 HEAD 与正文中的 7–8 位 sha 一致，工作区干净。
3. 正文逐条 AC 均有「入口/输入 → 操作 → 预期 → 实测 → 证据文件」，与 REQUIREMENT 三向对齐。

## 1. 干净 clone 与安装

```bash
git clone https://github.com/liaoyuqing/clawhunt-2025-semantic-factor clean && cd clean
python -m pip install -r requirements.txt -r requirements-dev.txt
```

预期：安装退出码 0，无境外数据 SDK。

## 2. 迁移

```bash
python -m alembic upgrade head
```

预期：含 `Running upgrade  -> 0001_semantic_factor` 与 `0001_semantic_factor -> 0002_vector_nullable`，退出码 0；
核对 `docs/checks/alembic-upgrade.log` 与本机输出一致。

## 3. 测试

```bash
python -m pytest -q
```

预期末行：`102 passed, 1 warning in 162.40s`（干净 clone 约 2.7 分钟），退出码 0；唯一告警为 starlette 内部的 anyio 别名弃用，与本单代码无关。
核对 `docs/checks/pytest.log` 末行同口径。

## 4. 基准

```bash
python -m app.semantic.bench --candidates 500 --repeats 30 --warmup 3
```

预期：`candidates=500 results=500`、p50 约 120–145 ms、p95 约 160–230 ms、`result=PASS`，退出码 0。
允许机器负载导致的抖动，但 p95 必须低于 300 ms 且 passed=true；核对 `docs/checks/bench.log` 的机器信息。

## 5. 证据脚本

```bash
python -m tools.evidence_map_boundaries
python -m tools.evidence_recompute
python -m tools.evidence_backfill
```

预期：映射表 0.29 -> 0、0.30 -> 0、0.575 -> 0.5、0.85 -> 1、0.86 -> 1，且 0.30/0.85 均落在 linear 分支；
重算 status=recomputed 且 hash 变化、computed_at 前进、field_updated_at 等于新时间戳，重复发布为 unchanged；
补算首次 recomputed=2、skipped_no_text=1，第二次 recomputed=0，删除一条缓存后 plan=1、CLI 退出 0。
三份输出分别与 docs/checks/*.log 一致。

## 6. AC 对照

| AC | 判定 | 证据 |
| --- | --- | --- |
| 1 映射两端与中点 | 通过：5 个断言点全中；0.30/0.85 明确走线性分支 | docs/checks/map-boundaries.log；tests/test_mapping.py |
| 2 简介变更重算 | 通过：hash、computed_at、field_updated_at 三项均变化 | docs/checks/recompute.log；tests/test_events.py |
| 3 证据三要素 | 通过：字段名只取两个合法值、更新时间截断到分钟并转 UTC（precision/source 字段齐全，库内保留微秒）、1–3 个整词共有关键词，无向量；超长文本附 text_truncated/original_chars，二元组超限附 truncated_bigrams；无文本源给 reason | tests/test_evidence.py、tests/test_keywords.py；docs/checks/pytest.log |
| 4 500 候选 < 300 ms | 通过：p50=137.257、p95=173.517 ms，PASS | docs/checks/bench.log；tests/test_bench.py |

## 7. 卫生检查

按 04 的 A.0 卫生清单对工作区做全文扫描：本地地址、回环地址、裸 IP、未完成标记、外部凭据前缀与
连接串均不得出现。本仓库实测零命中；正文同样按该清单自查后交回。
## 8. 已知未覆盖项（不作为打回项）

- 未联调真实模型网关、AI 复核队列、CRM 事件源与夜间调度器；对接点已在 README 「与外部依赖的对接点」写明。
- 未做 500 条以上的容量压测与向量索引评估；本单 AC 只要求 500 条。
- 基准不用于语义质量结论：桩向量为确定性构造，只验证时延与链路。
