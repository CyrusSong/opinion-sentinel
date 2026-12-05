# Opinion Sentinel

Opinion Sentinel 是面向品牌运营、产品质量和舆情分析人员的中文舆情监测与风险研判系统。它从 CSV、RSS/Atom 或 API 接入评论和报道，把同一品牌、产品或问题方面的文本汇成事件，生成带风险等级、评分依据和原文摘录的报告，供审核人员决定哪些事件需要跟进。

## 解决什么问题

- **哪些反馈值得优先看？** 单条负面评论很难反映事件规模。系统按品牌、车型或问题方面聚合反馈，结合负面占比、来源数、文本量和安全类关键词计算风险等级，帮助审核人员安排核查顺序。
- **多个来源是否在转述同一段话？** 系统将空白规范化后正文相同的文本归为一条报告证据，保留转载来源、代表文档编号、原文摘录和已有链接。审核人员可以回查原文，判断多个来源是否提供了独立信息。
- **一条预警是怎样产生的？** 事件详情保留风险规则版本、各节点的执行状态与耗时、报告和审核记录。审核人员可以查看评分原因、核查原文，再批准或驳回。中高风险事件获批后，系统才把预警写入待投递队列。

## 从文本到预警

```mermaid
flowchart TD
    A["CSV · RSS/Atom · 文档 API"] --> B["入库去重与文档情感分析"]
    B --> C["按规则聚合或手动选择文档创建事件"]
    C --> D["事件理解 → 情感复核 → 证据归并"]
    D --> E["风险规则计算等级与原因"]
    E --> F["生成报告并检查摘要和处置建议"]
    F --> G["人工核查原文，批准或驳回"]
    G -->|中高风险且获批| H["Outbox 投递预警事件"]
```

LangGraph 按固定顺序运行各节点。情感复核节点统计负面文本、标记低置信度文档，并汇总安全、售后、续航、价格、交付等方面。风险由规则计算，报告默认由模板生成。启用本地 Ollama 后，模型根据已有证据和评分撰写摘要与建议。系统检查摘要是否覆盖已识别的问题方面、建议是否包含具体核查动作。模型报告未通过检查时，最多修复一次。事实核实由审核人员完成。

## 技术栈

| 模块 | 技术 | 在项目中的作用 |
| --- | --- | --- |
| 接口与工作台 | FastAPI、Pydantic、Streamlit | 校验输入，提供采集、事件审核、标注与评估界面 |
| 研判与模型 | LangGraph、可选 Transformers / PyTorch、Ollama | 编排固定流程。文档情感分析默认使用词典规则，可切换分类模型或本地方面级情感抽取 |
| 数据存储 | SQLAlchemy 异步接口、SQLite / PostgreSQL | 保存原文、分析结果、事件、节点轨迹与审核记录 |
| 后台任务与消息 | 采集和聚合 Worker、Outbox、可选 Kafka 和 Redis | 定时执行采集和聚合，投递待发送事件，使用 Redis 跨进程协调同一事件的分析锁 |

## 本地启动

需要 Python 3.11 或更高版本。默认配置使用 SQLite、内存事件总线、规则情感分析和模板报告，可直接在本机启动。以下为 Windows PowerShell 命令。

```powershell
git clone https://github.com/CyrusSong/opinion-sentinel.git
cd opinion-sentinel
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[frontend]"
.\.venv\Scripts\python scripts/dev_server.py
```

在 Linux 或 macOS 上，将上述命令中的 `.\.venv\Scripts\python` 替换为 `.venv/bin/python`。启动脚本同时运行工作台和 API。工作台默认监听本机 7100 端口，API 的 Swagger 页面可以直接试用接口。[打开工作台](http://127.0.0.1:7100) · [打开 API 文档](http://127.0.0.1:8000/docs)

## 用自己的数据生成第一份报告

1. 准备一份 UTF-8 编码的 CSV，每行一条文本。默认正文列名为 `content`，可在界面中指定其他列名。可选列有 `external_id`、`url`、`author`、`published_at`、`brand`、`product`。保留原始 URL 方便从报告回查，发布时间使用 ISO 8601 格式。
2. 在工作台的 **数据采集** 页选择 CSV，填写名称、来源标识和后端可读取的文件路径。保留 **新文档立即执行情感分析**，点击 **创建数据源**，再选中该来源并点击 **立即采集**。
3. 在 API 文档执行 `GET /documents`，记下属于同一事件的文档 ID。执行 `POST /events`，填写事件标题 `title` 和文档 ID 列表 `document_ids`。将返回的事件 ID 传给 `POST /events/{event_id}/analyze`，即可研判这批文档。
4. 打开 **事件审核** 页，选中该事件，查看风险分、触发原因和报告。展开 **原始证据** 核对摘录与来源，填写审核决定和意见。

持续监测时，可在 **聚合规则** 页指定与文档一致的品牌、时间窗、最少文档数和最少来源数，并勾选自动研判。规则处理最近一个已结束的对齐时间窗，优先采用发布时间，缺失时采用采集时间。对于较早的历史材料，可直接按第 3 步选择文档。后台定时运行时分别启动 `opinion-collect-worker` 和 `opinion-aggregate-worker`。

## 配置与源码

- **更换模型**　将 `.env.example` 复制为 `.env` 后修改配置。使用 `SENTIMENT_PROVIDER=transformers` 时，额外安装 `python -m pip install -e ".[ml]"`（在项目虚拟环境中执行）。使用 `SENTIMENT_PROVIDER=ollama` 或 `REPORT_PROVIDER=ollama` 时，先启动本地 Ollama 并拉取 `OLLAMA_MODEL` 指定的模型。[配置模板](.env.example)
- **使用外部服务**　仓库提供 PostgreSQL、Redis、Kafka、Ollama 的 Compose 配置。API、工作台和 Worker 由本机 Python 环境启动。启用 Kafka 投递时运行 `opinion-outbox`，消费原始文档消息时运行 `opinion-analysis-worker`。[容器配置](docker-compose.yml) · [连接配置模板](fullstack.env.template)
- **阅读研判实现**　从工作流定义查看节点执行顺序，再看风险因子、分级阈值和报告检查条件。[LangGraph 工作流](app/agents/graph.py) · [风险规则](app/risk.py) · [报告质量检查](app/report_quality_gate.py)
- **标注与评估**　工作台支持双人标注、分歧仲裁和数据集版本管理。命令行脚本可使用自备标注数据评估情感和风险识别，或对比规则、单 Agent 与多 Agent 的输出。[评估入口](scripts/run_evaluation.py) · [流程对照](scripts/run_agent_comparison.py)

本项目采用 [MIT 许可证](LICENSE)。
