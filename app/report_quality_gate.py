from typing import Any

ACTION_TERMS = (
    "核查",
    "核实",
    "复核",
    "联系",
    "回应",
    "处理",
    "跟进",
    "监测",
    "排查",
    "沟通",
    "整改",
    "召回",
    "解决",
)
UNSAFE_ACTION_TERMS = (
    "删除负面",
    "删除重复负面",
    "删除投诉",
    "删帖",
    "压制舆情",
    "隐瞒证据",
)


def evaluate_report_quality(
    *,
    event_summary: dict[str, Any],
    report_summary: str,
    recommendation: str,
) -> dict[str, Any]:
    """Deterministic quality gate; it does not claim semantic fact verification."""

    violations = []
    summary = report_summary.strip()
    if not summary:
        violations.append(
            {"code": "EMPTY_SUMMARY", "message": "报告摘要为空"}
        )
    expected_aspects = sorted(set(event_summary.get("aspects", [])))
    missing_aspects = [aspect for aspect in expected_aspects if aspect not in summary]
    if missing_aspects:
        violations.append(
            {
                "code": "ASPECT_COVERAGE",
                "message": "摘要遗漏事件已识别的问题方面",
                "missing_aspects": missing_aspects,
            }
        )
    action_text = recommendation.strip()
    for prefix in ("人工复核与处置建议：", "人工复核与处置建议:", "人工复核与处置建议"):
        action_text = action_text.removeprefix(prefix).strip()
    if any(term in recommendation for term in UNSAFE_ACTION_TERMS):
        violations.append(
            {
                "code": "UNSAFE_EVIDENCE_ACTION",
                "message": "建议包含删除负面信息、投诉或隐瞒证据等不当处置",
            }
        )
    if not action_text or not any(term in action_text for term in ACTION_TERMS):
        violations.append(
            {
                "code": "MISSING_ACTION",
                "message": "建议只有占位表述、风险指标或泛化内容，缺少实际核查或处置动作",
            }
        )
    return {
        "status": "REVIEW_REQUIRED" if violations else "PASS",
        "evaluation_type": "DETERMINISTIC_HEURISTIC_GATE",
        "checked_aspects": expected_aspects,
        "violations": violations,
        "limitation": "该门槛只检查方面覆盖和处置建议规则，不能替代人工事实核验或语义质量评审。",
    }
