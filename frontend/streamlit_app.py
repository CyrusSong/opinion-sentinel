import json

import streamlit as st

from frontend.api_client import ApiClient
from frontend.metrics import risk_distribution, summarize_events

st.set_page_config(page_title="Opinion Sentinel", page_icon="🛡️", layout="wide")
st.title("多源舆情监测与多 Agent 风险研判")
st.caption("数据采集 → 情感分析 → 事件聚合 → 多 Agent 研判 → 人工审核")

anonymous_api = ApiClient()
try:
    health = anonymous_api.health()
except Exception as exc:
    st.error(f"无法连接后端服务：{exc}")
    st.code("python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000")
    st.stop()

auth_enabled = health.get("auth_enabled", False)
if auth_enabled and not st.session_state.get("access_token"):
    with st.sidebar:
        st.subheader("登录标注协同平台")
        with st.form("annotation-login"):
            username = st.text_input("用户名")
            password = st.text_input("密码", type="password")
            login_submitted = st.form_submit_button("登录", type="primary")
        if login_submitted:
            try:
                login_result = anonymous_api.post(
                    "/auth/login",
                    {"username": username, "password": password},
                )
                st.session_state["access_token"] = login_result["access_token"]
                st.session_state["current_user"] = login_result["user"]
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        st.info("登录后按角色显示可执行的标注与仲裁操作。")
    st.stop()

api = ApiClient(token=st.session_state.get("access_token"))
current_user = st.session_state.get("current_user")
current_role = current_user["role"] if current_user else "ADMIN"
with st.sidebar:
    st.success("后端服务正常")
    if current_user:
        st.write(f"用户：**{current_user['display_name']}**")
        st.write(f"角色：**{current_role}**")
        if st.button("退出登录"):
            del st.session_state["access_token"]
            del st.session_state["current_user"]
            st.rerun()
    else:
        st.write("模式：**本地免登录管理员**")
    st.write(f"事件总线：**{health.get('event_bus')}**")
    st.write(f"缓存：**{health.get('cache')}**")
    st.write(f"情感模型：**{health.get('sentiment_provider')}**")
    st.write(f"报告模型：**{health.get('report_provider')}**")
    if st.button("刷新数据"):
        st.rerun()
    st.caption("修改数据源或规则后，页面会重新加载最新结果。")


def action(caption: str, method: str, path: str, payload: dict | None = None):
    with st.spinner(caption):
        try:
            result = api.post(path, payload)
            st.success("操作完成")
            return result
        except Exception as exc:
            st.error(str(exc))
            return None


def source_history(source_id: int) -> None:
    runs = api.get(f"/sources/{source_id}/runs")
    if runs:
        st.dataframe(runs, width="stretch")
    else:
        st.info("该数据源还没有运行记录")


def rule_history(rule_id: int) -> None:
    runs = api.get(f"/aggregation-rules/{rule_id}/runs")
    if runs:
        st.dataframe(runs, width="stretch")
    else:
        st.info("该规则还没有运行记录")


overview_tab, collection_tab, aggregation_tab, review_tab, evaluation_tab, annotation_tab = st.tabs(
    ["业务总览", "数据采集", "聚合规则", "事件审核", "评估分析", "标注质检"]
)

with overview_tab:
    events = api.events()
    documents = api.documents(limit=500)
    metrics = summarize_events(events, documents)
    columns = st.columns(5)
    for column, label, key in zip(
        columns,
        ["最近文档（最多 500 条）", "其中已分析", "舆情事件", "待人工审核", "高风险事件"],
        ["documents", "analyzed_documents", "events", "pending_review", "high_risk"],
        strict=True,
    ):
        column.metric(label, metrics[key])

    left, right = st.columns(2)
    with left:
        st.subheader("风险分布")
        distribution = risk_distribution(events)
        st.bar_chart(
            [{"风险等级": level, "事件数": count} for level, count in distribution.items()],
            x="风险等级",
            y="事件数",
            sort=False,
        )
    with right:
        st.subheader("最近事件")
        if events:
            st.dataframe(
                [
                    {
                        "ID": item["id"],
                        "标题": item["title"],
                        "风险": item["risk_level"],
                        "状态": item["status"],
                    }
                    for item in events
                ],
                width="stretch",
            )
        else:
            st.info("暂无事件，请先采集数据并创建聚合规则。")

    st.subheader("最近采集文档")
    if documents:
        st.dataframe(
            [
                {
                    "ID": item["id"],
                    "来源": item["source"],
                    "品牌": item.get("brand"),
                    "情感": (item.get("analysis") or {}).get("sentiment", "待分析"),
                    "内容": item["content"][:100],
                }
                for item in documents[:30]
            ],
            width="stretch",
        )
    else:
        st.info("暂无采集文档。")

with collection_tab:
    st.subheader("新建数据源")
    source_type = st.selectbox("类型", ["rss", "csv"], format_func=str.upper)
    with st.form("create-source"):
        name = st.text_input("名称")
        uri = st.text_input(
            "Feed URL 或后端本地 XML 路径" if source_type == "rss" else "后端本地 CSV 路径",
            key=f"source-uri-{source_type}",
        )
        source_name = st.text_input("来源标识")
        brand = st.text_input("品牌（可选）")
        product = st.text_input("车型（可选）")
        interval = st.number_input("采集间隔（秒）", min_value=30, value=300)
        analyze = st.checkbox("新文档立即执行情感分析", value=True)
        content_column = st.text_input(
            "CSV 内容列名（仅 CSV）",
            value="content",
            disabled=source_type != "csv",
        )
        submitted = st.form_submit_button("创建数据源")
        if submitted and not all(value.strip() for value in (name, uri, source_name)):
            st.error("请填写数据源名称、地址和来源标识。")
        elif submitted:
            created = action(
                "正在创建数据源",
                "POST",
                "/sources",
                {
                    "name": name,
                    "source_type": source_type,
                    "uri": uri,
                    "interval_seconds": int(interval),
                    "config": {
                        "source_name": source_name,
                        "brand": brand.strip() or None,
                        "product": product or None,
                        "analyze": analyze,
                        "content_column": content_column,
                    },
                },
            )
            if created:
                st.json(created)

    st.subheader("数据源与运行记录")
    sources = api.sources()
    if sources:
        st.dataframe(sources, width="stretch")
        selected_source = st.selectbox(
            "选择要操作的数据源",
            sources,
            format_func=lambda item: f"#{item['id']} {item['name']}",
        )
        if st.button("立即采集", type="primary"):
            result = action(
                "正在采集，请稍候",
                "POST",
                f"/sources/{selected_source['id']}/collect",
            )
            if result:
                st.json(result)
        source_history(selected_source["id"])
    else:
        st.info("暂无数据源，请在上方登记 RSS 或 CSV 来源。")

with aggregation_tab:
    st.subheader("新建聚合规则")
    with st.form("create-rule"):
        rule_name = st.text_input("规则名称")
        rule_brand = st.text_input("品牌", key="rule-brand")
        rule_product = st.text_input("车型（可选）", key="rule-product")
        aspect = st.selectbox("问题方面", ["全部", "安全", "售后", "续航", "价格", "交付"])
        window_minutes = st.number_input("窗口长度（分钟）", min_value=1, value=60)
        min_documents = st.number_input("最少文档数", min_value=1, value=3)
        min_sources = st.number_input("最少独立来源数", min_value=1, value=1)
        auto_analyze = st.checkbox("自动执行多 Agent 风险研判", value=True)
        rule_interval = st.number_input("调度间隔（秒）", min_value=30, value=60)
        submitted = st.form_submit_button("创建聚合规则")
        if submitted and not (rule_name.strip() and rule_brand.strip()):
            st.error("请填写规则名称和品牌。")
        elif submitted:
            created = action(
                "正在创建规则",
                "POST",
                "/aggregation-rules",
                {
                    "name": rule_name,
                    "brand": rule_brand,
                    "product": rule_product or None,
                    "aspect": None if aspect == "全部" else aspect,
                    "window_minutes": int(window_minutes),
                    "min_documents": int(min_documents),
                    "min_distinct_sources": int(min_sources),
                    "auto_analyze": auto_analyze,
                    "interval_seconds": int(rule_interval),
                },
            )
            if created:
                st.json(created)

    st.subheader("规则与执行历史")
    rules = api.rules()
    if rules:
        st.dataframe(rules, width="stretch")
        selected_rule = st.selectbox(
            "选择要执行的规则",
            rules,
            format_func=lambda item: f"#{item['id']} {item['name']}",
        )
        if st.button("立即聚合与研判", type="primary"):
            result = action(
                "正在聚合并调用多 Agent",
                "POST",
                f"/aggregation-rules/{selected_rule['id']}/run",
            )
            if result:
                st.json(result)
        rule_history(selected_rule["id"])
    else:
        st.info("暂无聚合规则，请先创建。")

with review_tab:
    events = api.events()
    if not events:
        st.info("暂无舆情事件。")
    else:
        selected_event = st.selectbox(
            "选择事件",
            events,
            format_func=lambda item: (
                f"#{item['id']} {item['title']}｜{item['risk_level']}｜{item['status']}"
            ),
        )
        detail = api.event(selected_event["id"])
        event = detail["event"]
        left, right = st.columns([1, 2])
        with left:
            st.metric("风险等级", event["risk_level"])
            st.write("审核状态", event["status"])
            st.write(event["summary"])
        with right:
            for risk in detail["risk_assessments"]:
                st.subheader(f"风险分：{risk['score']}")
                st.json(risk["factors"])
                for reason in risk["reasons"]:
                    st.write(f"- {reason}")

        for run in detail["agent_runs"]:
            output = run.get("output", {})
            st.subheader(f"Agent 执行轨迹：{run['status']}")
            st.caption(f"Trace ID：{run['trace_id']}｜Graph：{run['graph_version']}")
            node_traces = output.get("node_traces", [])
            if node_traces:
                st.markdown("**节点级执行轨迹**")
                st.dataframe(
                    [
                        {
                            "步骤": trace["sequence"],
                            "节点": trace["node"],
                            "职责": trace["role"],
                            "状态": trace["status"],
                            "耗时（ms）": trace["duration_ms"],
                            "输出摘要": json.dumps(
                                trace.get("output", {}),
                                ensure_ascii=False,
                            ),
                        }
                        for trace in node_traces
                    ],
                    width="stretch",
                )
                for trace in node_traces:
                    if trace["status"] == "FAILED":
                        st.error(f"{trace['node']}：{trace.get('error')}")
                    elif trace["status"] == "DEGRADED":
                        for warning in trace.get("warnings", []):
                            st.warning(f"{trace['node']}：{warning}")
            if run.get("error"):
                st.error(run["error"])
            report = output.get("report", {})
            if report:
                st.write(f"报告提供方：`{report.get('provider')}`")
                quality_gate = report.get("quality_gate", {})
                if quality_gate:
                    if quality_gate["status"] == "PASS":
                        st.success("报告质量门槛：PASS（仅表示通过确定性规则检查）")
                    else:
                        st.warning("报告质量门槛：REVIEW_REQUIRED")
                        for violation in quality_gate.get("violations", []):
                            st.write(f"- {violation['code']}：{violation['message']}")
                repair_attempt = report.get("repair_attempt", 0)
                st.write(f"报告修复次数：`{repair_attempt}`")
                repair_history = report.get("repair_history", [])
                if repair_history:
                    with st.expander("查看报告修复记录"):
                        st.dataframe(repair_history, width="stretch")
                st.markdown(report.get("markdown", ""))
                for warning in report.get("warnings", []):
                    st.warning(warning)
            st.markdown("**原始证据**")
            for evidence in output.get("evidence", []):
                with st.expander(f"{evidence['evidence_id']}｜{evidence['source']}"):
                    st.write(evidence["quote"])
                    st.caption(evidence["note"])
                    if evidence.get("url"):
                        st.link_button("查看原始来源", evidence["url"])

        if event["status"] == "PENDING_REVIEW":
            st.subheader("人工审核")
            with st.form(f"review-{event['id']}"):
                reviewer = st.text_input("审核人")
                decision = st.selectbox("决定", ["APPROVED", "REJECTED"])
                comment = st.text_area("审核意见")
                submitted = st.form_submit_button("提交审核")
                if submitted:
                    if not reviewer.strip():
                        st.error("请填写审核人")
                    else:
                        result = action(
                            "正在提交审核",
                            "POST",
                            f"/events/{event['id']}/review",
                            {
                                "reviewer": reviewer,
                                "decision": decision,
                                "comment": comment,
                            },
                        )
                        if result:
                            st.json(result)
        else:
            st.info("该事件已完成审核，审核历史见下方。")
        if detail["reviews"]:
            st.dataframe(detail["reviews"], width="stretch")

with evaluation_tab:
    st.subheader("运行新评估")
    provider = st.selectbox(
        "模型方案",
        ["transformers", "ollama", "heuristic"],
        format_func=lambda value: {
            "transformers": "中文开源模型",
            "ollama": "本地 Ollama 方面级模型",
            "heuristic": "启发式基线",
        }[value],
    )
    if st.button("运行评估", type="primary"):
        result = action(
            "正在执行完整评估，请稍候",
            "POST",
            "/evaluation/run",
            {"provider": provider},
        )
        if result:
            st.session_state["evaluation_report_id"] = result["report_id"]
            st.rerun()

    reports = api.get("/evaluation/reports")
    if not reports:
        st.info("暂无评估报告。请在后端配置自有标注数据集后，选择模型并运行评估。")
    else:
        report_ids = [item["report_id"] for item in reports]
        preferred = st.session_state.get("evaluation_report_id")
        selected_report_id = st.selectbox(
            "选择历史报告",
            report_ids,
            index=report_ids.index(preferred) if preferred in report_ids else 0,
        )
        report = api.get(f"/evaluation/reports/{selected_report_id}")
        sentiment = report["sentiment"]
        metrics = sentiment["metrics"]
        risk = report["risk"]
        agents = report["agent_comparison"]

        metric_columns = st.columns(5)
        for column, label, key in zip(
            metric_columns,
            ["Accuracy", "Macro-F1", "负面 Recall", "方面识别 F1", "情感 Bad Case"],
            ["accuracy", "macro_f1", "negative_recall", "aspect_f1", "bad_case_count"],
            strict=True,
        ):
            value = sentiment[key] if key == "bad_case_count" else metrics[key]
            column.metric(label, value if isinstance(value, int) else f"{value:.4f}")

        left, right = st.columns(2)
        with left:
            st.subheader("风险事件评估")
            st.write(f"Macro-F1：`{risk['metrics']['macro_f1']:.4f}`")
            st.write(f"高风险 Recall：`{risk['high_risk_recall']:.4f}`")
            st.write(f"低风险误报率：`{risk['low_risk_false_alarm_rate']:.4f}`")
            st.dataframe(risk["cases"], width="stretch")
        with right:
            st.subheader("规则、单 Agent 与多 Agent 对照")
            if "rule_only" in agents:
                comparison_rows = []
                for label, key in [
                    ("成功率", "success_rate"),
                    ("风险一致性", "risk_consistency_rate"),
                    ("证据归并正确率", "evidence_grouping_accuracy"),
                    ("证据完整率", "evidence_integrity_rate"),
                    ("平均节点数", "average_node_count"),
                    ("平均耗时（ms）", "average_latency_ms"),
                    ("P95 耗时（ms）", "p95_latency_ms"),
                    ("Bad Case 数", "bad_case_count"),
                ]:
                    comparison_rows.append(
                        {
                            "指标": label,
                            "规则方案": agents["rule_only"].get(key),
                            "单 Agent": agents["baseline"].get(key),
                            "多 Agent": agents["multi_agent"].get(key),
                        }
                    )
                st.dataframe(comparison_rows, width="stretch")
                with st.expander("查看 Agent 结构 Bad Case"):
                    st.dataframe(agents.get("bad_cases", []), width="stretch")
            else:
                st.json(agents["baseline"])
                st.json(agents["multi_agent"])
            st.caption("当前对照仅比较工作流结构、证据与风险一致性，不评价生成质量。")

        st.subheader("难度分组与混淆矩阵")
        left, right = st.columns(2)
        with left:
            difficulty_rows = [
                {"难度": name, **values}
                for name, values in sentiment["difficulty_breakdown"].items()
            ]
            st.dataframe(difficulty_rows, width="stretch")
        with right:
            confusion_rows = [
                {"真实标签": label, **counts}
                for label, counts in sentiment["confusion_matrix"].items()
            ]
            st.dataframe(confusion_rows, width="stretch")

        st.subheader("情感 Bad Case")
        if sentiment["bad_cases"]:
            st.dataframe(sentiment["bad_cases"], width="stretch")
        else:
            st.success("当前报告没有情感 Bad Case。")
        with st.expander("查看方面识别 Bad Case"):
            st.dataframe(sentiment.get("aspect_bad_cases", []), width="stretch")

        if report.get("aspect_sentiment"):
            aspect_result = report["aspect_sentiment"]
            st.subheader("方面级情感评估")
            aspect_columns = st.columns(4)
            for column, label, key in zip(
                aspect_columns,
                ["成对 F1", "样本完全匹配率", "已匹配方面情感正确率", "Bad Case"],
                ["pair_f1", "exact_match_rate", "sentiment_accuracy_on_matched_aspects", "bad_case_count"],
                strict=True,
            ):
                value = aspect_result[key]
                column.metric(label, value if isinstance(value, int) else f"{value:.4f}")
            st.write(
                f"证据精确匹配率：`{aspect_result.get('evidence_exact_match_rate', 0):.4f}`；"
                f"模型错误数：`{aspect_result.get('error_count', 0)}`"
            )
            aspect_rows = [
                {"方面": aspect, **values}
                for aspect, values in aspect_result["per_aspect"].items()
            ]
            st.dataframe(aspect_rows, width="stretch")
            with st.expander("查看方面级情感 Bad Case"):
                st.dataframe(aspect_result["bad_cases"], width="stretch")

        st.subheader("下载与报告摘要")
        download_specs = [
            ("下载情感评估 JSON", "sentiment"),
            ("下载风险评估 JSON", "risk"),
            ("下载 Agent 对照 JSON", "agent_comparison"),
        ]
        if report.get("aspect_sentiment"):
            download_specs.append(("下载方面级情感 JSON", "aspect_sentiment"))
        download_columns = st.columns(len(download_specs))
        for column, (label, key) in zip(download_columns, download_specs, strict=True):
            column.download_button(
                label,
                data=json.dumps(report[key], ensure_ascii=False, indent=2),
                file_name=f"{selected_report_id}-{key}.json",
                mime="application/json",
            )
        with st.expander("查看报告摘要"):
            st.markdown(report["summary_markdown"])

with annotation_tab:
    st.subheader("双人标注一致性")
    agreement = api.get("/annotation/agreement")
    metric_columns = st.columns(4)
    for column, label, key in zip(
        metric_columns,
        ["整体一致率", "方面完全一致率", "证据完全一致率", "原始冲突样本"],
        [
            "overall_label_agreement_rate",
            "aspect_pair_exact_agreement_rate",
            "evidence_exact_agreement_rate",
            "conflict_count",
        ],
        strict=True,
    ):
        value = agreement[key]
        display_value = value if isinstance(value, int) else f"{value:.2%}"
        column.metric(label, display_value)

    left, right = st.columns(2)
    with left:
        st.write(f"整体情感 Kappa：`{agreement['overall_sentiment_kappa']:.4f}`")
        aspect_kappa = (
            f"{agreement['aspect_sentiment_kappa']:.4f}"
            if agreement["aspect_kappa_comparable"]
            else "不可比（两名标注者的方面记录数不同）"
        )
        st.write(f"方面级 Kappa：`{aspect_kappa}`")
        st.caption("Kappa 不仅看一致率，还会考虑随机一致性。")
    with right:
        st.write(f"方面＋情感 F1：`{agreement['aspect_pair_f1']['f1']:.4f}`")
        st.write(f"精确率：`{agreement['aspect_pair_f1']['precision']:.4f}`")
        st.write(f"召回率：`{agreement['aspect_pair_f1']['recall']:.4f}`")

    seed = st.number_input("划分随机种子", min_value=1, value=42)

    with st.expander("从文档库导入授权标注任务"):
        selected_documents = st.multiselect(
            "选择已采集文档",
            documents,
            format_func=lambda item: f"#{item['id']}｜{item['content'][:60]}",
        )
        authorization_reference = st.text_input(
            "授权依据或数据来源登记编号",
            value="",
            help="记录授权文件、数据协议或内部审批编号；合成测试数据也应明确标记。",
        )
        synthetic_source = st.checkbox("这些是本机合成测试文档", value=False)
        assignee_a = st.text_input("标注员 A 用户名")
        assignee_b = st.text_input("标注员 B 用户名")
        authorization_confirmed = st.checkbox(
            "我确认所选文档已获得标注使用授权，且已完成必要脱敏",
            value=False,
        )
        if st.button(
            "导入为双标注草稿任务",
            disabled=current_role != "ADMIN",
        ):
            if not selected_documents:
                st.error("请至少选择一条文档")
            else:
                imported = action(
                    "正在写入 PostgreSQL 标注任务",
                    "POST",
                    "/annotation/tasks/import",
                    {
                        "document_ids": [item["id"] for item in selected_documents],
                        "authorization_reference": authorization_reference,
                        "authorization_confirmed": authorization_confirmed,
                        "annotator_a": assignee_a,
                        "annotator_b": assignee_b,
                        "synthetic": synthetic_source,
                    },
                )
                if imported:
                    st.json(imported)
                    st.info("请刷新后录入两名标注者的结果。")

    annotation_tasks = api.get("/annotation/tasks")
    with st.expander("录入双人标注并保存审计记录"):
        if annotation_tasks:
            st.dataframe(
                [
                    {
                        "样本": item["sample_id"],
                        "状态": item["status"],
                        "来源文档": item["source_document_id"],
                        "合成数据": item["synthetic"],
                        "授权依据": item["authorization_reference"],
                    }
                    for item in annotation_tasks
                ],
                width="stretch",
            )
            annotation_options = [
                *([item for item in annotation_tasks if item["status"] == "DRAFT"]),
                *([item for item in annotation_tasks if item["status"] == "READY"]),
            ]
            selected_task = st.selectbox(
                "选择标注任务",
                annotation_options,
                format_func=lambda item: (
                    f"{item['sample_id']}｜{item['status']}｜{item['text'][:50]}"
                ),
            )
            annotator_name = st.selectbox(
                "当前标注者",
                [item["annotator"] for item in selected_task["annotations"]],
            )
            existing_annotation = next(
                item
                for item in selected_task["annotations"]
                if item["annotator"] == annotator_name
            )
            with st.form(
                f"annotation-{selected_task['sample_id']}-{annotator_name}"
            ):
                submitted_sentiment = st.selectbox(
                    "整体情感",
                    ["NEGATIVE", "NEUTRAL", "POSITIVE"],
                    index=(
                        ["NEGATIVE", "NEUTRAL", "POSITIVE"].index(
                            existing_annotation["sentiment"]
                        )
                        if existing_annotation.get("sentiment")
                        else 0
                    ),
                )
                submitted_aspects_text = st.text_area(
                    "方面＋情感＋原文证据（JSON 数组）",
                    value=json.dumps(
                        existing_annotation.get("aspect_sentiments", []),
                        ensure_ascii=False,
                        indent=2,
                    ),
                    height=180,
                    key=f"aspects-{selected_task['sample_id']}-{annotator_name}",
                )
                submitted_needs_review = st.checkbox(
                    "仍需复核",
                    value=existing_annotation.get("needs_review", False),
                )
                annotation_submitted = st.form_submit_button(
                    "保存标注提交",
                    disabled=current_role not in {"ADMIN", "ANNOTATOR"},
                )
            if annotation_submitted:
                try:
                    submitted_aspects = json.loads(submitted_aspects_text)
                    if not isinstance(submitted_aspects, list):
                        raise ValueError("方面标注必须是 JSON 数组")
                except (json.JSONDecodeError, ValueError) as exc:
                    st.error(f"方面标注格式不正确：{exc}")
                    submitted_aspects = None
                if submitted_aspects is not None:
                    submission = action(
                        "正在持久化标注与审计记录",
                        "POST",
                        f"/annotation/tasks/{selected_task['sample_id']}/annotations",
                        {
                            "annotator": annotator_name,
                            "sentiment": submitted_sentiment,
                            "aspect_sentiments": submitted_aspects,
                            "needs_review": submitted_needs_review,
                        },
                    )
                    if submission:
                        st.json(submission)
                        st.info("两名标注者均完成后任务才会进入一致性检查。")
        else:
            st.info("暂无标注任务，请先导入授权文档。")

    st.subheader("第三方仲裁")
    if current_role == "ANNOTATOR":
        review_tasks = []
        st.info("标注员只能查看并提交自己的任务，仲裁由独立角色处理。")
    else:
        review_tasks = api.get("/annotation/review-tasks")
        st.write(f"当前待仲裁：**{len(review_tasks)}** 条")
    if review_tasks:
        selected_review = st.selectbox(
            "选择待仲裁样本",
            review_tasks,
            format_func=lambda item: f"{item['sample_id']}｜{item['text']}",
        )
        with st.expander("查看原文和两名标注者结果"):
            st.write(selected_review["text"])
            st.json(selected_review["annotations"])
        with st.form(f"arbitrate-{selected_review['sample_id']}"):
            arbitrator = st.text_input(
                "第三方仲裁人",
                value=current_user["username"] if current_user else "",
            )
            decision = st.selectbox("仲裁结论", ["RESOLVED", "NEEDS_REVIEW"])
            arbitrated_sentiment = st.selectbox(
                "仲裁后的整体情感",
                ["NEGATIVE", "NEUTRAL", "POSITIVE"],
                index=["NEGATIVE", "NEUTRAL", "POSITIVE"].index(
                    selected_review["annotations"][0]["sentiment"]
                ),
            )
            default_aspects = selected_review["annotations"][0].get(
                "aspect_sentiments", []
            )
            aspects_text = st.text_area(
                "方面＋情感＋原文证据（JSON 数组）",
                value=json.dumps(default_aspects, ensure_ascii=False, indent=2),
                height=220,
            )
            arbitration_note = st.text_area("仲裁说明")
            arbitrate_submitted = st.form_submit_button(
                "提交仲裁并生成新版本",
                type="primary",
                disabled=current_role not in {"ADMIN", "ARBITRATOR"},
            )
        if arbitrate_submitted:
            try:
                parsed_aspects = json.loads(aspects_text)
                if not isinstance(parsed_aspects, list):
                    raise ValueError("方面标注必须是 JSON 数组")
            except (json.JSONDecodeError, ValueError) as exc:
                st.error(f"方面标注格式不正确：{exc}")
                parsed_aspects = None
            if parsed_aspects is not None:
                arbitration = action(
                    "正在保存第三方仲裁结果",
                    "POST",
                    "/annotation/arbitrate",
                    {
                        "sample_id": selected_review["sample_id"],
                        "arbitrator": arbitrator,
                        "decision": decision,
                        "sentiment": (
                            arbitrated_sentiment if decision == "RESOLVED" else None
                        ),
                        "aspect_sentiments": (
                            parsed_aspects if decision == "RESOLVED" else []
                        ),
                        "note": arbitration_note,
                    },
                )
                if arbitration:
                    st.session_state["annotation_arbitration"] = arbitration
                    result = action(
                        "正在生成新的不可变数据集版本",
                        "POST",
                        "/annotation/build",
                        {"seed": int(seed)},
                    )
                    if result:
                        st.session_state["annotation_split_counts"] = result[
                            "split_counts"
                        ]
                        st.session_state["annotation_report_path"] = result[
                            "report_path"
                        ]
                        st.session_state["annotation_version"] = result["version"]
                        st.success(
                            f"已生成 {result['version']}，剩余待仲裁 "
                            f"{result['needs_review_count']} 条；刷新后可继续下一条。"
                        )
    elif current_role != "ANNOTATOR":
        st.success("所有冲突均已处理，当前没有待仲裁样本。")

    st.subheader("生成独立数据集")
    if st.button(
        "生成训练、验证、测试和复核集合",
        type="primary",
        disabled=current_role not in {"ADMIN", "ARBITRATOR"},
    ):
        result = action(
            "正在执行一致性检查与分组划分",
            "POST",
            "/annotation/build",
            {"seed": int(seed)},
        )
        if result:
            st.session_state["annotation_split_counts"] = result["split_counts"]
            st.session_state["annotation_report_path"] = result["report_path"]
            st.session_state["annotation_version"] = result["version"]
    if st.session_state.get("annotation_split_counts"):
        st.write(f"最新生成版本：`{st.session_state['annotation_version']}`")
        st.json(st.session_state["annotation_split_counts"])
        st.caption(st.session_state["annotation_report_path"])

    st.subheader("数据集版本")
    versions = api.get("/annotation/versions")
    if versions:
        st.dataframe(
            [
                {
                    "版本": item["version"],
                    "创建时间": item["created_at"],
                    "达成一致": item["agreed_count"],
                    "仲裁解决": item["arbitrated_count"],
                    "待复核": item["needs_review_count"],
                    "随机种子": item["seed"],
                }
                for item in reversed(versions)
            ],
            width="stretch",
        )
        selected_version = st.selectbox(
            "查看版本清单",
            versions,
            format_func=lambda item: item["version"],
            index=len(versions) - 1,
        )
        manifest = api.get(f"/annotation/versions/{selected_version['version']}")
        with st.expander("查看来源哈希、样本数量和文件校验值"):
            st.json(manifest)
        st.download_button(
            "下载版本清单 JSON",
            data=json.dumps(manifest, ensure_ascii=False, indent=2),
            file_name=f"{manifest['version']}-manifest.json",
            mime="application/json",
        )
    else:
        st.info("尚未生成数据集版本。")

    st.subheader("原始双人标注冲突")
    st.caption("仲裁不会覆盖原始标注；已仲裁样本仍保留在这里用于审计。")
    if agreement["conflicts"]:
        conflict_rows = [
            {
                "样本": item["sample_id"],
                "事件": item["event_id"],
                "冲突类型": ", ".join(item["conflict_types"]),
                "文本": item["text"],
            }
            for item in agreement["conflicts"]
        ]
        st.dataframe(conflict_rows, width="stretch")
    else:
        st.success("当前没有冲突样本。")
    st.download_button(
        "下载一致性报告 JSON",
        data=json.dumps(agreement, ensure_ascii=False, indent=2),
        file_name="annotation-agreement.json",
        mime="application/json",
    )
