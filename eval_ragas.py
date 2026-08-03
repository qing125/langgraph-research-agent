"""
RAGAS 自动化评测 — 适配 DashScope（通义千问）
目标：替代 private_kb_bot2.0 的手写评测，使用工业标准 RAGAS 框架

📖 RAGAS 四大核心指标：
┌─────────────────────┬──────────────────────────────────┐
│ Faithfulness        │ 回答内容是否忠实于检索上下文       │
│                     │ (没有编造/幻觉)                    │
├─────────────────────┼──────────────────────────────────┤
│ Answer Relevance    │ 回答是否切题                       │
├─────────────────────┼──────────────────────────────────┤
│ Context Precision   │ 召回文档中正确相关文档的比例         │
├─────────────────────┼──────────────────────────────────┤
│ Context Recall      │ 所有相关信息是否都被召回           │
└─────────────────────┴──────────────────────────────────┘

用法：
  cd D:\pythonai\agent
  python eval_ragas.py

注意：RAGAS 需要一个 LLM 来当"裁判"打分——我们用 DashScope API 代替 OpenAI
"""
import os
import json
import logging
from pathlib import Path
from dotenv import load_dotenv

# --- 环境配置 ---
load_dotenv()
logging.basicConfig(level=logging.INFO, format='[%(name)s] %(message)s')
logger = logging.getLogger(__name__)

# --- Langfuse RAGAS 分数推送 ---
from tracing.ragas_integration import push_ragas_scores_to_langfuse


# ============================================================
# RAGAS + DashScope 适配层
# ============================================================
try:
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    HAS_RAGAS = True
except ImportError:
    HAS_RAGAS = False
    logger.warning("ragas 未安装，跳过评测")


def get_dashscope_llm(model_name: str = "qwen-plus"):
    """
    将 DashScope 包装成 RAGAS 需要的 LangChain LLM 接口

    📖 核心原理：RAGAS 默认用 OpenAI GPT-4o 当裁判。我们替换成一个
               OpenAI 兼容接口的 LLM，指向 DashScope API 即可。
    """
    dashscope_url = os.getenv(
        "QWEN_API_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
    )
    api_key = os.getenv("DASHSCOPE_API_KEY", "")

    if not api_key:
        raise ValueError("请设置 DASHSCOPE_API_KEY")

    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base=dashscope_url,
        temperature=0.3,
        max_tokens=1024,
        timeout=60,
        max_retries=2
    )
    return LangchainLLMWrapper(llm)


def get_dashscope_embedding_model():
    """
    获取 Embedding —— RAGAS 需要它来计算相似度
    本地使用 BGE-small-zh-v1.5（和 V2.0 RAG 保持一致）
    """
    base_dir = os.path.join(os.path.dirname(__file__), "..", "private_kb_bot2.0")
    # 优先使用 V2.0 的 HuggingFace Embedding（如果已下载）
    hf_endpoint = os.getenv("HF_ENDPOINT", "https://hf-mirror.com")

    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        model_path = "BAAI/bge-small-zh-v1.5"
        embeddings = HuggingFaceEmbeddings(
            model_name=model_path,
            model_kwargs={"device": "cpu"},  # Windows 无 GPU 时用 CPU
            encode_kwargs={"normalize_embeddings": True}
        )
        return LangchainEmbeddingsWrapper(embeddings)
    except Exception as e:
        logger.warning(f"HF Embedding 不可用 ({e})，回退到 OpenAI Embedding")
        api_key = os.getenv("DASHSCOPE_API_KEY", "")
        if not api_key:
            raise
        from langchain_openai import OpenAIEmbeddings
        return LangchainEmbeddingsWrapper(
            OpenAIEmbeddings(
                model="text-embedding-v3",
                api_key=api_key,
                openai_api_base=os.getenv(
                    "QWEN_API_URL",
                    "https://dashscope.aliyuncs.com/compatible-mode/v1"
                )
            )
        )


# ============================================================
# 评测数据集（手动编写）
# ============================================================
# ⭐ 格式：每条样本 = [用户问题, 正确答案, 检索到的上下文]
# RAGAS 会用 LLM 裁判对比这三者打分
EVAL_DATASET_PATH = Path(__file__).parent / "eval_dataset_ragas.json"

DEFAULT_EVAL_DATA = [
    {
        "question": "比亚迪2024年新能源汽车销量是多少？",
        "answer": "比亚迪2024年全年销售新能源汽车超427万辆，同比增长约62%。",
        "contexts": [
            "【比亚迪集团2024年度财报】比亚迪全年新能源汽车总销量达到4,272,885辆，同比增长61.9%，远超市场预期的380万辆目标。其中纯电动车占比约43%，插电式混合动力车占比约57%。"
        ]
    },
    {
        "question": "特斯拉 FSD v13 在中国落地的最新进展是什么？",
        "answer": "截至2025年初，特斯拉 FSD v13 已获得中国工信部智能网联汽车准入试点资格，正在上海、北京进行道路测试。预计2025年内实现有限区域商用。",
        "contexts": [
            "【智驾行业新闻】2025年1月，特斯拉向工信部提交了 FSD v13 版本的智能驾驶辅助系统申报资料。根据公开文件，该系统已完成超过500万公里的无人驾驶测试数据收集。FSD v13 支持城市道路全场景自动驾驶，并在转向中心提供 L4 级别辅助驾驶能力。"
        ]
    },
    {
        "question": "磷酸铁锂电池和三元锂电池的核心区别是什么？",
        "answer": "磷酸铁锂(LFP)安全性高、循环寿命长(>3000次)，但能量密度较低(~160Wh/kg)；三元镍钴锰(NCM)能量密度高(~250Wh/kg)、低温性能好，但热稳定性较差、成本更高。LFP用于中低端车型，NCM用于高端长续航车型。",
        "contexts": [
            "【电池技术白皮书】磷酸铁锂(LFP)电池采用橄榄石结构，热失控温度约270°C，循环寿命普遍超过3000次，典型能量密度140-160Wh/kg。三元锂(NCM523/622/811)采用层状氧化物结构，热失控温度约150-200°C，循环寿命1500-2500次，能量密度可达200-250Wh/kg。LFP成本低约15-20%/kWh，但低温性能(-10°C下容量保持率约70%)不如三元锂(约85%)。"
        ]
    }
]


def load_eval_dataset() -> list:
    if EVAL_DATASET_PATH.exists():
        with open(EVAL_DATASET_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_EVAL_DATA


# ============================================================
# 主评测函数
# ============================================================
def run_evaluation():
    if not HAS_RAGAS:
        print("❌ 请先安装 ragas: pip install ragas")
        return

    print("=" * 60)
    print("🧪 RAGAS 自动化评测")
    print("=" * 60)

    # 1. 加载数据集
    data = load_eval_dataset()
    print(f"\n📋 评测样本数: {len(data)}")

    # 2. 构建评测集（转换为 Ragas 的 QueryContextAnswerPair 格式）
    samples = []
    for item in data:
        question = item["question"]
        answer = item["answer"]
        contexts = item.get("contexts", [])
        samples.append({
            "query": question,
            "contexts": contexts,
            "ground_truth": answer
        })

    dataset = EvaluationDataset.from_lists(
        names=["sample_" + str(i) for i in range(len(samples))],
        queries=[s["query"] for s in samples],
        contexts=[[c] for c in [s["contexts"] for s in samples]],
        ground_truths=[s["ground_truth"] for s in samples]
    )

    # 3. 初始化裁判 LLM（DashScope）+ Embedding
    llm = get_dashscope_llm()
    embedding_model = get_dashscope_embedding_model()

    # 4. 执行评测
    print("\n⏳ 开始评测...（每个样本会调用 LLM 作为裁判，共需 N*4 次调用）")
    print("   预计耗时: ~" + str(len(samples) * 30) + "秒\n")

    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

    results = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embedding_model,
        raise_exceptions=False
    )

    # --- Push RAGAS scores to Langfuse ---
    try:
        df = results.to_pandas()
        pushed = push_ragas_scores_to_langfuse(df)
        print(f"\n📡 RAGAS 分数已推送 {pushed} 个 score 到 Langfuse")
    except Exception as e:
        logger.warning(f"Langfuse score push failed: {e}")

    # 5. 输出结果
    print("\n" + "=" * 60)
    print("📊 评测结果汇总:")
    print("=" * 60)

    scores = results.to_pandas()[
        ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    ]

    metric_names = ["Faithfulness", "Answer Relevance", "Context Precision", "Context Recall"]
    for name, score in zip(metric_names, scores.mean()):
        bar = "█" * int(score * 40) + "░" * (40 - int(score * 40))
        print(f"  {name:>20s}: {score:.3f} |{bar}|")

    overall = scores.mean().mean()
    print(f"\n  {'Overall Score':>20s}: {overall:.3f}")
    print("=" * 60)

    # 6. 逐样本详情
    print("\n📝 逐样本详情:")
    df = results.to_pandas()
    for idx, row in df.iterrows():
        print(f"\n  --- 样本 #{idx + 1} ---")
        print(f"  问题: {row['query'][:60]}...")
        print(f"  答案: {str(row.get('answer', ''))[:80]}...")

    # 7. 导出 CSV
    csv_path = Path(__file__).parent / "eval_ragas_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n📁 详细报表已保存: {csv_path}")


if __name__ == "__main__":
    run_evaluation()
