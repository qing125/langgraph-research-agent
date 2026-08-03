"""
LangGraph 研报分析 Agent V3.0 — Day 52-60 项目产出
目标：V2.0 RAG 知识库 + 联网搜索的智能协同

架构演进:
─────────────── V2.0 ───────────────     ─────────────── V3.0 ───────────────
┌──────────────────────────┐          ┌─────────────────────────────────┐
│ Router: 一次性选所有路径   │          │ Stage-1 Router: 只选 KB        │
│ KB ∥ 网络 并行发起         │     →    │                              │
│ Analyst: 综合所有信息      │          │ GatherKB → QualityCheck → Stage-2Router │
│ HITL: 人工审批             │          │ KB够了→直接写报告              │
└──────────────────────────┘          │ KB不够→自动补搜web_search       │
                                      │ Analyst: 综合全部信息            │
                                      │ HITL: 人工审批                  │
                                      └─────────────────────────────────┘

🔑 核心改进：
1. 智能分阶段路由 —— 先查内部知识库，不够再上网搜（减少无效 API 调用）
2. 知识库服务降级 —— KB 不可用时自动切 web_search，整个 Pipeline 不崩溃
3. 质量评分机制 —— Analyst 根据召回文档数量和质量判断是否需要补充搜索
4. 统一工具接口 —— 复用 private_kb_bot2.0 的 /kb/query 接口
"""
import os
import json
import logging
from typing import TypedDict
import requests
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt as langgraph_interrupt
from tools.external_tools import web_search
# --- Langfuse 追踪模块（按需加载，不可用时静默降级） ---
from tracing.llm_tracer import TracedLLMClient
from tracing.graph_tracing import compile_graph_with_tracing

# --- 环境配置 ---
load_dotenv()
logging.basicConfig(level=logging.INFO, format='[%(name)s] %(message)s')
logger = logging.getLogger(__name__)


# ============================================================
# 📡 LLM 调用层（Native Tool Calling）
# ============================================================
class LLMClient:
    def __init__(self, api_key: str, base_url: str, model_name: str):
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name

    def chat(self, messages: list, tools: list | None = None) -> dict:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 4096,
            "top_p": 0.9,
        }
        if tools:
            payload["tools"] = tools

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        resp = requests.post(
            self.base_url, headers=headers, json=payload, timeout=120
        )
        resp.raise_for_status()
        message = resp.json()["choices"][0]["message"]

        tool_calls = message.get("tool_calls", [])
        if tool_calls:
            tc = tool_calls[0]
            return {
                "has_tool_call": True,
                "tool_name": tc["function"]["name"],
                "tool_args": json.loads(tc["function"]["arguments"]),
                "content": message.get("content", ""),
                "raw_tool_calls": tool_calls
            }
        return {
            "has_tool_call": False,
            "tool_name": None,
            "tool_args": None,
            "content": message.get("content", ""),
            "raw_tool_calls": []
        }


# ============================================================
# 🔧 工具函数实现
# ============================================================
def execute_query_knowledge_base(query: str) -> dict:
    """
    调用 V2.0 RAG 的 /kb/query 接口

    Returns:
        {
            "success": bool,
            "status": "ok" | "empty" | "error",
            "doc_count": int,
            "context_length": int,
            "context": str,
            "message": str
        }
    """
    kb_api_url = os.getenv("KB_API_URL", "")
    kb_api_key = os.getenv("KB_ACCESS_KEY", "")

    if not kb_api_url:
        return {
            "success": False, "status": "config_missing",
            "doc_count": 0, "context_length": 0, "context": "",
            "message": "[知识库未配置] 请在 .env 中设置 KB_API_URL"
        }

    url = f"{kb_api_url}/kb/query"
    headers = {"X-API-Key": kb_api_key, "Content-Type": "application/json"} if kb_api_key else {"Content-Type": "application/json"}

    try:
        resp = requests.post(url, json={"query": query}, headers=headers, timeout=30)
        data = resp.json()

        if data.get("code") == 200:
            docs = data["data"].get("final_docs", [])
            context = data["data"].get("llm_context", "")
            return {
                "success": True,
                "status": "ok" if len(docs) > 0 else "empty",
                "doc_count": len(docs),
                "context_length": len(context),
                "context": context[:3000],
                "message": f"成功召回 {len(docs)} 条相关文档"
            }
        else:
            return {
                "success": False, "status": "api_error",
                "doc_count": 0, "context_length": 0, "context": "",
                "message": f"❌ 知识库查询失败: {data.get('msg', '未知错误')}"
            }

    except requests.exceptions.ConnectionError:
        return {
            "success": False, "status": "service_unavailable",
            "doc_count": 0, "context_length": 0, "context": "",
            "message": f"[知识库不可用] 无法连接 {kb_api_url}。请先启动 V2.0: cd private_kb_bot2.0 && python run.py"
        }
    except Exception as e:
        return {
            "success": False, "status": "error",
            "doc_count": 0, "context_length": 0, "context": "",
            "message": f"❌ 知识库查询异常: {type(e).__name__}: {e}"
        }


def execute_web_search(query: str) -> dict:
    """
    执行网络搜索

    Returns:
        {
            "success": bool,
            "status": "ok" | "failed",
            "snippet": str
        }
    """
    try:
        result = web_search(query)
        snippet = result[:2000]
        return {
            "success": True,
            "status": "ok" if "错误" not in result and "超时" not in result else "failed",
            "snippet": snippet
        }
    except Exception as e:
        return {
            "success": False, "status": "error",
            "snippet": f"[搜索失败] {type(e).__name__}: {e}"
        }


def execute_calculator(expression: str) -> str:
    try:
        from tools.external_tools import calculator
        return calculator(expression)
    except ImportError:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"✅ 计算结果: {result}"


TOOL_MAP = {
    "query_knowledge_base": execute_query_knowledge_base,
    "web_search": execute_web_search,
    "calculator": execute_calculator,
}


# ============================================================
# State 定义
# ============================================================
class ResearchAgentState(TypedDict):
    user_question: str                        # 用户原始问题
    kb_result: dict                           # 知识库检索结果
    web_result: dict                          # 网络搜索结果
    report_draft: str                         # 研报草稿
    approval_decision: dict                   # 人工审批结果
    stage: str                                # 当前阶段: "stage1" | "stage2" | "done"
    iteration_count: int                      # 修订迭代计数


# ============================================================
# Node: Router（路由决策）
# ============================================================
SYSTEM_PROMPT_ROUTER = """你是一个资深金融分析师的智能助手。你的任务是为分析师选择最佳的信息搜集路径。

根据用户的问题类型，选择以下一种或多种检索方式：
- 【知识库】当问题涉及企业内部文档（产品规格、运维手册、内部制度等）时使用
- 【互联网搜索】当问题涉及市场行情、新闻热点、公开数据等外部信息时使用
- 【两者都选】如果问题既需要内部资料也需要外部验证，则同时使用两种

请严格按以下 JSON 格式回复，不要添加任何其他文字：
{"sources": ["知识库", "互联网搜索"]}  ← 只选一个或多个，不能为空
或者
{"sources": ["计算器"]}  ← 纯数学计算

注意：sources 数组中的值必须是以下之一："知识库"、"互联网搜索"、"计算器"
"""

# ============================================================
# 环境变量 & 构建
# ============================================================
API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
BASE_URL = os.getenv("QWEN_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
MODEL_NAME = os.getenv("QWEN_MODEL_NAME", "qwen-plus")

if not API_KEY:
    print("⚠️  缺少 DASHSCOPE_API_KEY，请检查 .env 文件")
    raise SystemExit(1)


# ============================================================
# Node: Stage-1 Router（只选知识库）
# ============================================================
SYSTEM_PROMPT_STAGE1 = """你是一个智能研究助手。收到用户的研究问题后，判断信息搜集路径。

回答规则：
- 如果问题涉及企业内部文档（产品规格、运维手册、内部制度等）→ {"action": "query_kb"}
- 如果问题是关于外部公开信息（市场行情、新闻热点、行业数据、供应链、政策法规等）→ {"action": "web_search"}
- 如果是纯数学/计算类问题 → {"action": "query_kb"} （走计算器工具）

请严格按 JSON 格式回复：{"action": "..."}，不要添加任何其他文字。
"""

STAGE1_TEMPLATE = [{"role": "system", "content": SYSTEM_PROMPT_STAGE1}]


def stage1_router_node(state: ResearchAgentState) -> dict:
    logger.info(f"\n[Stage1-Router] 分析问题: {state['user_question'][:80]}")

    client = TracedLLMClient(API_KEY, BASE_URL, MODEL_NAME)
    messages = STAGE1_TEMPLATE[:]
    messages.append({"role": "user", "content": state['user_question']})

    response = client.chat(messages)
    content = response.get("content", "")

    # 解析 action
    try:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(content[start:end+1])
            action = parsed.get("action", "skip_to_analyst")
        else:
            action = "skip_to_analyst"
    except (json.JSONDecodeError, ValueError):
        action = "skip_to_analyst"

    logger.info(f"🛤️ Stage-1 Action: {action}")
    return {"stage": action, "iteration_count": state["iteration_count"]}


# ============================================================
# Node: Gather KB（仅查知识库）
# ============================================================
def gather_kb_node(state: ResearchAgentState) -> dict:
    question = state["user_question"]
    logger.info(f"\n[KB] 查询知识库...")

    result = execute_query_knowledge_base(question)
    status = result.get("status", "error")

    logger.info(f"✅ [KB] status={status}, docs={result.get('doc_count', 0)}, msg={result.get('message', '')[:60]}")
    return {"kb_result": result, "stage": "done", "iteration_count": state["iteration_count"]}


# ============================================================
# Node: Stage-2 Router（决定是否需要补充搜索）
# ============================================================
SYSTEM_PROMPT_STAGE2 = """研究报告助手收到了用户问题的知识库检索结果。
请你判断这些信息是否足够撰写一份完整的专业研报。

如果知识库召回了 >= 3 条高质量文档 → 回答：{"need_web_search": false}
如果知识库召回 < 3 条或内容为空 → 回答：{"need_web_search": true, "reason": "简要说明原因"}

请严格按 JSON 格式回复：
{"need_web_search": true/false, "reason": "..."}

注意：只输出 JSON，不要任何额外文字。
"""

STAGE2_TEMPLATE = [{"role": "system", "content": SYSTEM_PROMPT_STAGE2}]


def stage2_router_node(state: ResearchAgentState) -> dict:
    kb = state.get("kb_result", {})
    kb_status = kb.get("status", "unknown")
    kb_msg = kb.get("message", "")
    doc_count = kb.get("doc_count", 0)
    context_len = kb.get("context_length", 0)

    logger.info(f"[Stage2-Router] KB结果: status={kb_status}, docs={doc_count}, ctx={context_len}")

    client = TracedLLMClient(API_KEY, BASE_URL, MODEL_NAME)

    prompt = f"""用户问题: {state['user_question']}

知识库返回状态: {kb_msg}
知识库召回文档数: {doc_count}
知识库上下文长度: {context_len}字符

请判断是否需要启动互联网搜索作为补充。"""

    messages = STAGE2_TEMPLATE[:]
    messages.append({"role": "user", "content": prompt})

    response = client.chat(messages)
    content = response.get("content", "")

    try:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end > start:
            parsed = json.loads(content[start:end+1])
            need_web = parsed.get("need_web_search", False)
            reason = parsed.get("reason", "自动判断")
        else:
            need_web, reason = False, "JSON 解析失败，默认不补充"
    except (json.JSONDecodeError, ValueError):
        need_web, reason = False, "解析异常，默认不补充"

    logger.info(f"🔄 Stage-2 Decision: need_web_search={need_web}, reason={reason}")
    return {"stage": "web_needed" if need_web else "ready_for_analyst", "iteration_count": state["iteration_count"]}


# ============================================================
# Node: Gather Web（搜索补充）
# ============================================================
def gather_web_node(state: ResearchAgentState) -> dict:
    question = state["user_question"]
    logger.info(f"\n[Web] 搜索网络...")

    result = execute_web_search(question)
    snippet = result.get("snippet", "")
    success = result.get("success", False)

    logger.info(f"✅ [Web] success={success}, snippet_len={len(snippet)}")
    return {"web_result": result, "stage": "ready_for_analyst", "iteration_count": state["iteration_count"]}


# ============================================================
# Node: Analyst（分析研判 + 生成研报）
# ============================================================
SYSTEM_PROMPT_ANALYST = """你是一名资深行业分析师，正在撰写一份专业研报。

你将收到用户问题以及从不同渠道收集的信息。
现在需要：
1. 综合所有信息，提取关键数据
2. 如果有矛盾信息，标注争议点
3. 按照研报标准格式输出

研报格式要求：
## 一、核心结论（3-5句话概括）
## 二、数据来源与事实依据
## 三、分析与判断
## 四、风险提示
## 五、建议行动

注意：
- 不确定的数据要标注置信度（高/中/低）
- 引用数据必须标明来源
- 如果某些信息不足以支撑结论，明确指出
"""

ANALYST_TEMPLATE = [{"role": "system", "content": SYSTEM_PROMPT_ANALYST}]


def analyst_node(state: ResearchAgentState) -> dict:
    logger.info("\n[Analyst] 开始综合分析...")

    client = TracedLLMClient(API_KEY, BASE_URL, MODEL_NAME)
    messages = ANALYST_TEMPLATE[:]

    # 拼接信息
    info_parts = []

    kb = state.get("kb_result", {})
    if kb.get("success") and kb.get("context"):
        kb_ctx = kb.get("context", "")[:2000]
        kb_msg = kb.get("message", "")
        info_parts.append(f"\n=== 【企业知识库】({kb_msg}) ===\n{kb_ctx}")

    web = state.get("web_result", {})
    if web.get("success") and web.get("snippet"):
        info_parts.append(f"\n=== 【互联网搜索】 ===\n{web.get('snippet', '')[:2000]}")

    combined_info = "\n".join(info_parts) if info_parts else "[未获取到任何有效信息]"

    prompt = f"""
用户问题: {state['user_question']}

已收集信息:{combined_info}

请基于以上信息撰写分析报告。
如果信息不足，请明确指出哪些部分缺乏数据支撑。
"""
    messages.append({"role": "user", "content": prompt})

    response = client.chat(messages)
    draft = response.get("content", "")

    logger.info(f"📝 研报草稿完成 ({len(draft)}字符)")
    return {"report_draft": draft, "stage": "draft_ready", "iteration_count": state["iteration_count"]}


# ============================================================
# Node: Human Approval（人工审批）
# ============================================================
def human_approval_node(state: ResearchAgentState) -> dict:
    hitl = os.getenv("HITL", "").lower() == "true"
    draft_preview = state.get("report_draft", "")[:500]

    if hitl:
        decision = langgraph_interrupt(value={
            "draft_preview": draft_preview,
            "question": "是否发布此研报？（approved=true 或 false + feedback）"
        })

        if decision.get("approved", True):
            logger.info("✅ 研报审批通过")
            return {
                "approval_decision": {"status": "approved", "feedback": ""},
                "stage": "done",
                "iteration_count": state["iteration_count"]
            }
        else:
            feedback = decision.get("feedback", "需要修改")
            logger.info(f"⚠️ 研报被拒绝: {feedback}")
            return {
                "approval_decision": {"status": "rejected", "feedback": feedback},
                "stage": "revise_needed",
                "iteration_count": state["iteration_count"]
            }
    else:
        logger.info(f"\n✅ 审批通过（非交互模式）。草稿预览: {draft_preview[:200]}")
        return {
            "approval_decision": {"status": "auto_approved", "feedback": ""},
            "stage": "done",
            "iteration_count": state["iteration_count"]
        }


# ============================================================
# Node: Revise（根据反馈修改研报）
# ============================================================
def revise_node(state: ResearchAgentState) -> dict:
    logger.info("\n[Revise] 根据反馈修改研报...")

    client = TracedLLMClient(API_KEY, BASE_URL, MODEL_NAME)
    messages = ANALYST_TEMPLATE[:]
    feedback = state["approval_decision"].get("feedback", "请改进研报质量")

    kb = state.get("kb_result", {})
    web = state.get("web_result", {})

    kb_info = ""
    if kb.get("success") and kb.get("context"):
        kb_info = f"\n=== 【企业知识库】===\n{kb['context'][:2000]}"

    web_info = ""
    if web.get("success") and web.get("snippet"):
        web_info = f"\n=== 【互联网搜索】===\n{web['snippet'][:2000]}"

    combined_info = kb_info + web_info or "[无可用信息]"

    prompt = f"""
请根据以下反馈修改研报：

原始问题: {state['user_question']}
反馈: {feedback}

已有信息:{combined_info}

请针对反馈进行修改和完善，保持研报格式规范。
"""
    messages.append({"role": "user", "content": prompt})

    response = client.chat(messages)
    new_draft = response.get("content", "")

    logger.info(f"📝 修订完成 ({len(new_draft)}字符)")
    return {"report_draft": new_draft, "stage": "draft_ready", "iteration_count": state["iteration_count"] + 1}


# ============================================================
# Router: 条件路由（V3.0 两阶段路由）
# ============================================================
def route_stage1(state: ResearchAgentState) -> str:
    """Stage-1 Router 的路由函数"""
    action = state.get("stage", "skip_to_analyst")
    if action == "query_kb":
        return "gather_kb"
    elif action == "web_search":
        return "gather_web"
    else:
        return "analyst"


def route_post_kb(state: ResearchAgentState) -> str:
    """查完 KB 后，决定是否需要补充搜索"""
    kb = state.get("kb_result", {})
    kb_status = kb.get("status", "unknown")
    doc_count = kb.get("doc_count", 0)

    logger.info(f"[Route-PostKB] status={kb_status}, docs={doc_count}")

    # 知识库返回了 >=3 条文档 → 够用了，直接分析
    if kb_status == "ok" and doc_count >= 3:
        logger.info("✅ KB 数据充足 → 直接分析")
        return "analyst"

    # 否则进入 Stage-2 Router 做智能判断
    logger.info("📡 KB 数据不足/不可用 → 进入 Stage-2 Router")
    return "stage2_router"


def route_after_approval(state: ResearchAgentState) -> str:
    """审批后，决定继续修订还是结束"""
    status = state.get("approval_decision", {}).get("status", "auto_approved")
    max_iter = state.get("iteration_count", 0)

    if status == "rejected" and max_iter < 3:
        logger.info("🔄 修订次数 < 3，进入修改流程")
        return "revise"
    elif status == "rejected" and max_iter >= 3:
        logger.warning("⚠️ 已达最大修订次数，强制结束")
        return "__end__"
    else:
        logger.info("✅ 审批通过/自动通过，结束流程")
        return "__end__"


# ============================================================
# 构建图（V3.0 两阶段智能路由）
# ============================================================
builder = StateGraph(ResearchAgentState)

builder.add_node("stage1_router", stage1_router_node)
builder.add_node("gather_kb", gather_kb_node)
builder.add_node("stage2_router", stage2_router_node)
builder.add_node("gather_web", gather_web_node)
builder.add_node("analyst", analyst_node)
builder.add_node("human_approval", human_approval_node)
builder.add_node("revise", revise_node)

builder.add_edge(START, "stage1_router")
builder.add_conditional_edges("stage1_router", route_stage1, {
    "gather_kb": "gather_kb",
    "gather_web": "gather_web",  # web_search → 直接搜网络
    "analyst": "analyst"         # 不需要任何搜索 → 直接分析
})
# 🔑 查完 KB 后，根据数据质量决定下一步
builder.add_conditional_edges("gather_kb", route_post_kb, {
    "stage2_router": "stage2_router",
    "analyst": "analyst"
})
builder.add_edge("gather_web", "analyst")
builder.add_edge("analyst", "human_approval")
builder.add_conditional_edges("human_approval", route_after_approval, {
    "revise": "revise",
    "__end__": END
})
builder.add_edge("revise", "human_approval")

checkpointer = MemorySaver()
app = compile_graph_with_tracing(builder, checkpointer=checkpointer)


# ============================================================
# CLI 入口
# ============================================================
def run_research_agent(question: str, thread_id: str = None) -> ResearchAgentState:
    tid = thread_id or f"research-{hash(question) % 10000}"
    config = {"configurable": {"thread_id": tid}}

    print("\n" + "=" * 60)
    print(f"📊 研报分析 Agent V3.0 — 智能分阶段路由")
    print(f"   问题: {question}")
    print(f"   Thread: {tid}")
    print(f"   模型: {MODEL_NAME}")
    print(f"   HITL: {'开启' if os.getenv('HITL','').lower()=='true' else '关闭'}")
    print("=" * 60)

    result = app.invoke({
        "user_question": question,
        "kb_result": {},
        "web_result": {},
        "report_draft": "",
        "approval_decision": {},
        "stage": "initial",
        "iteration_count": 0
    }, config=config)

    # 打印最终研报
    if result.get("report_draft"):
        print("\n" + "=" * 60)
        print("📄 研报终稿:")
        print("=" * 60)
        print(result["report_draft"])
        print("=" * 60)
    else:
        print("\n⚠️ 未生成研报（可能是分析过程中终止）")

    # 查看 checkpoint 历史
    try:
        snapshots = list(checkpointer.list(config))
        if snapshots:
            print(f"\n📦 Checkpoints: {len(snapshots)} 个")
    except Exception as e:
        logger.warning(f"Checkpoint 查询失败: {e}")

    return result


if __name__ == "__main__":
    print("=" * 60)
    print("🤖 LangGraph 研报分析 Agent V3.0")
    print("=" * 60)

    print("\n💬 输入研究主题 (回车用默认): ")
    q = input().strip()
    if not q:
        print("\n📋 推荐测试:")
        print("  1. 分析一下新能源电动车行业的竞争格局")
        print("  2. 华为最新芯片的供应链情况如何？")
        q = "分析一下新能源电动车行业的竞争格局"

    run_research_agent(q)

    while True:
        try:
            q2 = input("\n💬 下一个研究主题 (quit/q/退出 结束): ").strip()
            if not q2:
                continue
            if q2.lower() in ('quit', 'q', 'exit', '退出'):
                break
            run_research_agent(q2)
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 再见！\n")
            break
        except Exception as e:
            logger.error(f"运行出错: {e}")
            print(f"\n❌ 错误: {e}\n")
