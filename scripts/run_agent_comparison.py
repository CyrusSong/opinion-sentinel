import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings
from app.evaluation import (
    compare_agent_variants,
    load_risk_events,
    load_sentiment_samples,
)
from app.reporting import OllamaNarrativeProvider

ROOT = Path(__file__).parents[1]


def summary_markdown(result: dict) -> str:
    r = result["rule_only"]
    b = result["baseline"]
    m = result["multi_agent"]
    bad_cases = [
        f"- `{case['event_id']}`／{case['variant']}：{'；'.join(case['reasons'])}"
        for case in result["bad_cases"][:20]
    ]
    return f"""# 规则、单 Agent 与多 Agent 对照

> 数据为人工合成功能评估集。结构指标不构成生成质量或真实业务准确率结论。

- 报告方案：{result['narrative_provider']}
- 事件数：{result['event_count']}
- 生成质量自动评价：未执行
- 人工盲评：未执行

| 指标 | 规则方案 | 单 Agent | 多 Agent |
|---|---:|---:|---:|
| 成功率 | {r['success_rate']:.4f} | {b['success_rate']:.4f} | {m['success_rate']:.4f} |
| 风险一致性 | {r['risk_consistency_rate']:.4f} | {b['risk_consistency_rate']:.4f} | {m['risk_consistency_rate']:.4f} |
| 证据归并正确率 | 不适用 | {b['evidence_grouping_accuracy']:.4f} | {m['evidence_grouping_accuracy']:.4f} |
| 证据完整率 | 不适用 | {b['evidence_integrity_rate']:.4f} | {m['evidence_integrity_rate']:.4f} |
| 报告风险一致率 | 不适用 | {b['report_risk_consistency_rate']:.4f} | {m['report_risk_consistency_rate']:.4f} |
| 平均节点数 | {r['average_node_count']:.0f} | {b['average_node_count']:.0f} | {m['average_node_count']:.0f} |
| 平均耗时（ms） | {r['average_latency_ms']:.4f} | {b['average_latency_ms']:.4f} | {m['average_latency_ms']:.4f} |
| P95 耗时（ms） | {r['p95_latency_ms']:.4f} | {b['p95_latency_ms']:.4f} | {m['p95_latency_ms']:.4f} |
| Bad Case 数 | {r['bad_case_count']} | {b['bad_case_count']} | {m['bad_case_count']} |

## Bad Case

{chr(10).join(bad_cases) if bad_cases else '- 本次没有结构 Bad Case。'}

## 解释边界

单 Agent 基线有意不执行转载归并，因此可以验证证据归并节点的结构价值。
两种 Agent 使用相同原始文档、风险规则和报告提供方；多 Agent 额外执行专业化情感复核与证据归并。
延迟包含当前机器上的实际模型调用，不能外推为生产性能。
"""


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "datasets", help="Directory containing your labeled evaluation files")
    parser.add_argument("--provider", choices=["template", "ollama"], default="template")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.limit <= 10:
        raise ValueError("--limit must be between 1 and 10")
    samples = load_sentiment_samples(args.dataset_dir / "sentiment_labeled.jsonl")
    events = load_risk_events(args.dataset_dir / "risk_events.json")[: args.limit]
    narrative_provider = None
    provider_name = "template"
    if args.provider == "ollama":
        settings = get_settings()
        narrative_provider = OllamaNarrativeProvider(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            fallback_to_template=False,
        )
        provider_name = f"ollama:{settings.ollama_model}"
    result = await compare_agent_variants(
        events,
        samples,
        narrative_provider=narrative_provider,
    )
    result["narrative_provider"] = provider_name
    report_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{args.provider}"
    output_dir = ROOT / "evaluation" / "agent-comparisons" / report_id
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "agent_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    summary = summary_markdown(result)
    (output_dir / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    print(summary)
    print(f"Comparison artifact: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
