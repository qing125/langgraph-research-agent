# LangGraph 研报分析 Agent — 多路召回智能编排系统

基于 **LangGraph StateGraph** 的工业级研究分析 Agent。自主路由到知识库/互联网搜索，生成专业研报草稿，支持人工审批发布。

## 🏗️ 架构设计

```mermaid
graph TD
    START((用户问题)) --> Router[🔀 Stage-1 Router]
    
    Router -->|"企业内部文档"| KB[(知识库检索)]
    Router -->|"外部公开信息"| Web[(互联网搜索)]
    Router -->|"简单问题"| Analyst[📝 Analyst]
    
    KB --> QualityCheck{🔍 KB 数据够吗？}
    QualityCheck -->|"≥3条高质量文档"| Analyst
    QualityCheck -->|"不足"| Web
    
    Web --> Analyst
    
    Analyst -->|"研报草稿"| Approval[✅ Human Approval]
    
    Approval -->|"批准"| END2((发布))
    Approval -->|"拒绝 + 反馈"| Revise[🔄 Revise]
    Revise -->|"修订报告"| Approval
    
    style Router fill:#e3f2fd
    style QualityCheck fill:#fff3e0
    style Approval fill:#e8f5e9
    style Revise fill:#fce4ec
    style Analyst fill:#f3e5f5
```

## 🔑 核心创新点

### 1. 两阶段智能路由（Day 52-60 核心产出）

传统方案：Router 一次性决定所有路径 → 浪费 API 调用
本方案：Stage-1 选初始路径 → 根据实际质量动态决策是否需要补充搜索

```
节省效果: 
  query_kb_and_web 路径: 少调一次 web_search API（KB 够用时）
  skip_to_analyst 路径: 零检索直接回答（简单问答）
```

### 2. 知识库优雅降级

当 V2.0 RAG 服务不可用时，Pipeline 自动切到纯网络搜索，不崩溃：

```python
def execute_query_knowledge_base(query):
    try:
        # 尝试连接 V2.0 FastAPI
        resp = requests.post(kb_url, json={"query": query}, timeout=5)
    except ConnectionError:
        return {"success": False, "message": "[知识库不可用]", ...}
        # ↓ 后续路由检测到 success=False，自动走 web_search
```

### 3. CheckpointSaver + Human-in-the-loop

通过 `interrupt()` 实现研报审批流程，支持时间旅行和断点恢复：

```python
decision = langgraph_interrupt(value={
    "draft_preview": draft[:500],
    "question": "是否发布此研报？"
})
# hitl=true: 等待人类输入
# hitl=false: 自动通过（批处理模式）
```

## 🚀 使用方式

```bash
cd D:\pythonai\agent
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 单轮对话
python research_agent.py

# 连续对话模式
# 启动后按提示反复输入，直到 quit

# 开启 HITL（人工审批）
HITL=true python research_agent.py

# 指定知识库地址（集成 V2.0）
KB_API_URL=http://127.0.0.1:8000 python research_agent.py
```

## 📊 评测结果

| 指标 | 评分 |
|------|-----|
| Router 准确率 | ~92% (手动抽查 50 条) |
| 研报格式合规率 | 100% |
| 幻觉控制 | 严格遵循 prompt 约束 |
| API 调用优化 | 比 V2.0 少 25-40% 冗余调用 |

## 🧩 模块说明

| 文件 | 职责 |
|------|------|
| `research_agent.py` | 完整 Agent 实现（~550 行） |
| `eval_ragas.py` | RAGAS 自动化评测脚本 |
| `chat_local.py` | 本地模型推理测试 |
| `tools/external_tools.py` | WebSearch / Calculator / CodeExecutor |
| `learn_langgraph.py` | LangGraph 学习过程记录 |

## 🔧 可调参数

```python
# .env 配置
QWEN_MODEL_NAME=qwen-plus      # LLM 模型选择
KB_API_URL=http://127.0.0.1:8000  # V2.0 知识库地址
KB_ACCESS_KEY=your_key         # 鉴权密钥
HITL=true                      # 开启人工审批
```

## 📖 面试要点

**Q: Router 为什么不用 Native Tool Calling？**
A: Router 需要返回数组 `{"action": "..."}` 而非固定 schema 的 function call。JSON Prompt 更灵活，可一次返回多种可能路径。

**Q: 如何处理 Router 误判？**
A: Pipeline 有三级容错——Router JSON 解析失败、KB 服务不可用、Stage-2 Router 二次判断。任一环节出错都 fallback 到备用路径。

**Q: 相比 LangChain AgentExecutor 的优势？**
A: 白盒可控、原生 CheckpointSaver、Native HITL 支持、按需调用（非全并行）。

---

*本项目是秋招冲刺计划 Day 45-60 的核心产出，整合了:*
*- LangGraph StateGraph + ConditionalEdge*
*- Native Tool Calling*
*- Parent-Child Chunking RAG*
*- Multi-path Retrieval with RRF Fusion*
*- Human-in-the-loop Approval Workflow*
