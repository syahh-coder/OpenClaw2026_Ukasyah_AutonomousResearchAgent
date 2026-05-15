import json
from typing import Any, Literal, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from config import ACCURACY_THRESHOLD, GEMINI_MODEL, GOOGLE_API_KEY, MAX_RESEARCH_LOOPS
from tools.code_tools import python_train_evaluate, run_training
from tools.kaggle_tools import kaggle_dataset_search, search_kaggle_datasets
from tools.serp_tools import scholar_search
from tools.writer_tools import generate_research_report

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

# graph.py — bagian atas, ganti AgentState dan _default_state

from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages  # reducer bawaan LangGraph

class AgentState(TypedDict):
    messages:              Annotated[list, add_messages]  # auto-append, tidak overwrite
    next_agent:            str
    topic:                 str
    search_keywords:       str
    papers:                list
    datasets:              list
    dataset_found:         bool
    used_fallback_dataset: bool
    training_metrics:      dict
    accuracy:              float
    training_done:         bool
    report:                str
    report_ready:          bool
    loop_count:            int
    phase:                 str
# ---------------------------------------------------------------------------
# LLM & tool bindings (lazy init so app imports without API key)
# ---------------------------------------------------------------------------

_llm: BaseChatModel | None = None


def get_llm() -> BaseChatModel:
    global _llm
    if _llm is None:
        if not GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY (or GEMINI_API_KEY) is not set. "
                "Copy .env.example to .env and add your Google AI Studio key."
            )
        _llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=0,
            google_api_key=GOOGLE_API_KEY,
        )
    return _llm


def get_researcher_llm():
    return get_llm().bind_tools(RESEARCHER_TOOLS)


def get_coding_llm():
    return get_llm().bind_tools(CODING_TOOLS)


def get_writer_llm():
    return get_llm().bind_tools(WRITER_TOOLS)


RESEARCHER_TOOLS = [scholar_search, kaggle_dataset_search]
CODING_TOOLS = [python_train_evaluate]
WRITER_TOOLS = [generate_research_report]

researcher_tool_node = ToolNode(RESEARCHER_TOOLS)
coding_tool_node = ToolNode(CODING_TOOLS)
writer_tool_node = ToolNode(WRITER_TOOLS)


def _last_ai_message(messages: Sequence[BaseMessage]) -> AIMessage | None:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return msg
    return None


def _extract_tool_results(messages: Sequence[BaseMessage], tool_name: str) -> list[Any]:
    results = []
    pending: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                pending[call["id"]] = call["name"]
        if isinstance(msg, ToolMessage) and pending.get(msg.tool_call_id) == tool_name:
            try:
                results.append(json.loads(msg.content))
            except (json.JSONDecodeError, TypeError):
                results.append(msg.content)
    return results


# ---------------------------------------------------------------------------
# Coordinator — supervisor with autonomous loop rules (PRD Phase 4)
# ---------------------------------------------------------------------------

COORDINATOR_SYSTEM = """You are the Coordinator (Supervisor) of an autonomous research lab.

Your team:
- RESEARCHER: searches papers (SerpAPI/Google Scholar) and datasets (Kaggle API)
- CODING: trains/evaluates ML models via Python REPL (scikit-learn)
- WRITER: produces the final Markdown research report

Autonomous loop rules you MUST follow:
1. If no datasets found yet -> route to RESEARCHER
2. If dataset search failed (no real datasets) -> route to RESEARCHER with alternative keywords
3. If training not done yet but datasets exist -> route to CODING
4. If accuracy < 80% -> route to RESEARCHER to find hyperparameter tuning papers, then CODING again
5. If accuracy >= 80% and no final report -> route to WRITER
6. If final report exists -> respond with FINISH

Reply with exactly one routing token: RESEARCHER, CODING, WRITER, or FINISH.
Add a brief one-line reason after the token."""


def coordinator_node(state: dict[str, Any]) -> dict[str, Any]:
    topic = state.get("topic", "")
    loop_count = state.get("loop_count", 0)
    dataset_found = state.get("dataset_found", False)
    used_fallback = state.get("used_fallback_dataset", False)
    training_done = state.get("training_done", False)
    accuracy = state.get("accuracy", 0.0)
    report_ready = state.get("report_ready", False)
    phase = state.get("phase", "init")

    # --- Deterministic autonomous loop (PRD Condition A & B) ---
    if report_ready:
        goto = "end"
        response_text = "FINISH — Final report sudah dibuat."
        phase = "done"
    elif loop_count >= MAX_RESEARCH_LOOPS and not dataset_found:
        goto = "end"
        response_text = f"FINISH — Max loops ({MAX_RESEARCH_LOOPS}) tanpa dataset."
        phase = "failed"
# ← FIX: training_done dicek PERTAMA sebelum dataset check
    elif training_done and accuracy >= ACCURACY_THRESHOLD:
        goto = "writer"
        response_text = f"WRITER — Accuracy {accuracy:.1%} oke, buat report."
        phase = "writing"
    elif training_done and accuracy < ACCURACY_THRESHOLD and loop_count < MAX_RESEARCH_LOOPS:
        goto = "researcher"
        response_text = f"RESEARCHER — Accuracy {accuracy:.1%} kurang, cari tuning papers."
        phase = "tuning_research"
    elif not training_done and dataset_found:
        goto = "coding"
        response_text = "CODING — Dataset ada, mulai training."
        phase = "training"
    elif not training_done and (not dataset_found or (used_fallback and loop_count < MAX_RESEARCH_LOOPS)):
        goto = "researcher"
        response_text = "RESEARCHER — Cari dataset."
        phase = "research"
    else:
        # LLM fallback routing
        context = (
            f"Topic: {topic}\n"
            f"Phase: {phase}\n"
            f"Dataset found: {dataset_found}\n"
            f"Training done: {training_done}\n"
            f"Accuracy: {accuracy:.2%}\n"
            f"Report ready: {report_ready}\n"
            f"Loop count: {loop_count}/{MAX_RESEARCH_LOOPS}"
        )
        messages = [
            SystemMessage(content=COORDINATOR_SYSTEM),
            HumanMessage(content=context),
        ] + list(state.get("messages", []))[-6:]
        response = get_llm().invoke(messages)
        response_text = response.content
        upper = response_text.upper()
        if "RESEARCHER" in upper:
            goto = "researcher"
        elif "CODING" in upper:
            goto = "coding"
        elif "WRITER" in upper:
            goto = "writer"
        else:
            goto = "end"

    return {
        "messages": [AIMessage(content=response_text)],
        "next_agent": goto,
        "phase": phase,
    }


# ---------------------------------------------------------------------------
# Researcher node
# ---------------------------------------------------------------------------

RESEARCHER_SYSTEM = """You are the Senior Researcher agent.

Your tasks:
1. Call scholar_search to find relevant academic papers (title, citations, abstract).
2. Call kaggle_dataset_search to validate dataset availability on Kaggle.
3. If asked to find hyperparameter tuning, search for tuning/optimization papers.

Always call BOTH tools. Summarize findings concisely after tool results."""


def researcher_node(state: dict[str, Any]) -> dict[str, Any]:
    keywords = state.get("search_keywords") or state.get("topic", "machine learning")
    phase = state.get("phase", "research")

    if phase == "tuning_research":
        query = f"{keywords} hyperparameter tuning optimization cross-validation"
    else:
        query = keywords

    prompt = [
        SystemMessage(content=RESEARCHER_SYSTEM),
        HumanMessage(
            content=(
                f"Research topic: {state.get('topic', keywords)}\n"
                f"Search keywords: {query}\n"
                "Use scholar_search and kaggle_dataset_search now."
            )
        ),
    ]
    ai_msg = get_researcher_llm().invoke(prompt)

    # If model didn't call tools, force deterministic search
    if not ai_msg.tool_calls:
        kaggle_result = search_kaggle_datasets(query)
        from tools.serp_tools import _search_google_scholar

        papers = _search_google_scholar(query)
        summary = AIMessage(
            content=(
                f"Research complete for '{query}'. "
                f"Found {len(papers)} papers and {kaggle_result['count']} datasets."
            )
        )
        return _apply_research_results(
            state,
            papers,
            kaggle_result,
            query,
            [summary],
        )

    tool_messages = []
    papers: list = []
    kaggle_payload: dict = {}

    for call in ai_msg.tool_calls:
        if call["name"] == "scholar_search":
            raw = scholar_search.invoke(call["args"])
            parsed = json.loads(raw)
            papers = parsed.get("papers", [])
        elif call["name"] == "kaggle_dataset_search":
            raw = kaggle_dataset_search.invoke(call["args"])
            kaggle_payload = json.loads(raw)
        tool_messages.append(
            ToolMessage(content=raw, tool_call_id=call["id"])
        )

    if not kaggle_payload:
        kaggle_payload = search_kaggle_datasets(query)
    if not papers:
        from tools.serp_tools import _search_google_scholar

        papers = _search_google_scholar(query)

    followup = get_researcher_llm().invoke(prompt + [ai_msg] + tool_messages)
    return _apply_research_results(
        state, papers, kaggle_payload, query, [ai_msg] + tool_messages + [followup]
    )


def _apply_research_results(
    state: dict,
    papers: list,
    kaggle_payload: dict,
    query: str,
    messages: list,
) -> dict[str, Any]:
    real_found = kaggle_payload.get("dataset_found", False) and not kaggle_payload.get(
        "used_fallback", False
    )
    loop_count = state.get("loop_count", 0)

    # Gabungkan dengan hasil sebelumnya, jangan replace kalau kosong
    existing_papers = state.get("papers", [])
    new_papers = papers if papers else existing_papers  # ← jaga data lama

    existing_datasets = state.get("datasets", [])
    new_datasets = kaggle_payload.get("datasets", []) or existing_datasets  # ← jaga data lama

    if not real_found:
        loop_count += 1
        alt_keywords = f"{query} open dataset benchmark"
    else:
        alt_keywords = query

    return {
        "messages": messages,
        "papers": new_papers,
        "datasets": new_datasets,
        "dataset_found": kaggle_payload.get("dataset_found", False),
        "used_fallback_dataset": kaggle_payload.get("used_fallback", False),
        "search_keywords": alt_keywords,
        "loop_count": loop_count,
        "next_agent": "coordinator",
    }
# ---------------------------------------------------------------------------
# Coding node
# ---------------------------------------------------------------------------

CODING_SYSTEM = """You are the AI Engineer / Trainer agent.

Use python_train_evaluate to train a scikit-learn classifier.
Pick model_type from: random_forest, svm, gradient_boosting.
If hyperparameter tuning is needed, pass hyperparams_json with a JSON param grid.

After training, summarize accuracy and whether the 80% threshold was met."""


def coding_node(state: dict[str, Any]) -> dict[str, Any]:
    topic = state.get("topic", "machine learning")
    phase = state.get("phase", "training")
    prior_accuracy = state.get("accuracy", 0.0)

    model_type = "gradient_boosting" if phase == "tuning_research" or prior_accuracy > 0 else "random_forest"
    hyperparams = ""
    if phase == "tuning_research":
        hyperparams = json.dumps(
            {
                "clf__n_estimators": [100, 200, 300],
                "clf__max_depth": [5, 10, 15],
                "clf__learning_rate": [0.05, 0.1, 0.2],
            }
            if model_type == "gradient_boosting"
            else {
                "clf__n_estimators": [100, 200, 300],
                "clf__max_depth": [None, 10, 20],
            }
        )

    metrics = run_training(
        task_description=f"Train model for {topic}",
        dataset_topic=topic,
        model_type=model_type,
        hyperparams_json=hyperparams,
    )

    result_msg = AIMessage(
        content=(
            f"Training complete. Model: {metrics['model_type']}, "
            f"Test accuracy: {metrics['test_accuracy']:.2%}, "
            f"CV accuracy: {metrics['cv_accuracy_mean']:.2%}. "
            f"Threshold met: {metrics['meets_threshold']}."
        )
    )

    loop_count = state.get("loop_count", 0)
    if metrics["test_accuracy"] < ACCURACY_THRESHOLD:
        loop_count += 1

    return {
    "messages": [result_msg],
    "training_metrics": metrics,
    "accuracy": metrics["test_accuracy"],
    "training_done": True,
    "loop_count": loop_count,
    "next_agent": "coordinator",
    # tidak perlu return topic — TypedDict menjaganya otomatis
    }

# ---------------------------------------------------------------------------
# Writer node
# ---------------------------------------------------------------------------

WRITER_SYSTEM = """You are the Science Writer agent.

Use generate_research_report to produce the final Markdown paper.
Pass papers_json, datasets_json, and training_metrics_json as JSON strings."""


def writer_node(state: dict[str, Any]) -> dict[str, Any]:
    topic = state.get("topic", "Research Topic")
    papers = state.get("papers", [])
    datasets = state.get("datasets", [])
    metrics = state.get("training_metrics", {})

    raw = generate_research_report.invoke(
        {
            "topic": topic,
            "papers_json": json.dumps(papers),
            "datasets_json": json.dumps(datasets),
            "training_metrics_json": json.dumps(metrics),
            "extra_notes": "Autonomous multi-agent pipeline completed successfully.",
        }
    )
    payload = json.loads(raw)
    report = payload.get("full_report", raw)
    print(f"[WRITER] topic='{state.get('topic')}' | "
          f"papers={len(state.get('papers', []))} | "
          f"datasets={len(state.get('datasets', []))} | "
          f"accuracy={state.get('accuracy', 0):.2%}")
    return {
        "messages": [AIMessage(content=f"Final report generated.\n\n{report[:800]}...")],
        "report": report,
        "report_ready": True,
        "next_agent": "coordinator",
    }


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def route_from_coordinator(state: dict[str, Any]) -> Literal["researcher", "coding", "writer", "end"]:
    if state.get("report_ready"):
        return "end"
    next_agent = state.get("next_agent", "end")
    if next_agent not in ("researcher", "coding", "writer", "end"):
        return "end"
    return next_agent

def get_graph():
    workflow = StateGraph(AgentState)  # ← pakai AgentState, bukan dict
    # ... sisanya sama

    workflow.add_node("coordinator", coordinator_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("coding", coding_node)
    workflow.add_node("writer", writer_node)

    workflow.set_entry_point("coordinator")

    workflow.add_conditional_edges(
        "coordinator",
        route_from_coordinator,
        {
            "researcher": "researcher",
            "coding": "coding",
            "writer": "writer",
            "end": END,
        },
    )

    workflow.add_edge("researcher", "coordinator")
    workflow.add_edge("coding", "coordinator")
    workflow.add_edge("writer", "coordinator")

    return workflow.compile()


research_app = get_graph()


def run_research(topic: str) -> dict[str, Any]:
    get_llm()
    
    initial = {          # ← langsung dict, tidak perlu _default_state()
        "messages": [HumanMessage(content=f"Lakukan riset lengkap secara otonom tentang: {topic}")],
        "next_agent": "coordinator",
        "topic": topic,
        "search_keywords": topic,
        "papers": [],
        "datasets": [],
        "dataset_found": False,
        "used_fallback_dataset": False,
        "training_metrics": {},
        "accuracy": 0.0,
        "training_done": False,
        "report": "",
        "report_ready": False,
        "loop_count": 0,
        "phase": "init",
    }

    final_state = research_app.invoke(
        initial,
        config={"recursion_limit": (MAX_RESEARCH_LOOPS * 3) + 10}
    )

    return {
        "topic": topic,
        "phase": final_state.get("phase", "unknown"),
        "accuracy": final_state.get("accuracy", 0.0),
        "dataset_found": final_state.get("dataset_found", False),
        "loop_count": final_state.get("loop_count", 0),
        "training_metrics": final_state.get("training_metrics", {}),
        "papers": final_state.get("papers", []),
        "datasets": final_state.get("datasets", []),
        "report": final_state.get("report", ""),
        "messages": final_state.get("messages", []),
    }