import json
import re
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


# ---------------------------------------------------------------------------
# GenAI Helper: Robust JSON Extraction from LLM Output
# ---------------------------------------------------------------------------

def _parse_llm_json(response_content: Any) -> dict[str, Any]:
    """Safely extract and parse JSON from LLM response (string, list of dict parts, or markdown block)."""
    if isinstance(response_content, list):
        parts = []
        for part in response_content:
            if isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
            elif isinstance(part, str):
                parts.append(part)
            elif hasattr(part, "text"):
                parts.append(str(part.text))
            else:
                parts.append(str(part))
        text = " ".join(parts)
    elif hasattr(response_content, "content"):
        return _parse_llm_json(response_content.content)
    else:
        text = str(response_content)
    
    text = text.strip()
    # Strip markdown code fences if present
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        json_str = match.group(1)
    else:
        # Fallback: search for first { and last }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            json_str = text[start : end + 1]
        else:
            json_str = text

    try:
        return json.loads(json_str)
    except Exception as err:
        print(f"[JSON PARSE ERROR] Raw text: {text[:200]} | Error: {err}")
        return {}


# ---------------------------------------------------------------------------
# GenAI Intent Classification for Initial Input
# ---------------------------------------------------------------------------

INTENT_LLM_PROMPT = """You are an intelligent router for an Autonomous AI Research Agent.
Analyze the user's message and determine whether they want to conduct an autonomous research & ML pipeline, or if they are just chatting, greeting, asking a general question, or saying something unrelated.

User Message: "{user_input}"

Respond ONLY with valid JSON in this exact structure:
{{
  "intent": "RESEARCH" or "CHAT",
  "clean_topic": "The extracted clean research topic in English or Indonesian (e.g. 'stunting classification machine learning'), or empty string if CHAT",
  "chat_reply": "If intent is CHAT, provide a friendly Indonesian response. Explain what you can do (otonom research, paper Scholar, Kaggle dataset, training ML) and suggest providing a specific research topic."
}}"""


def run_lab(user_input: str) -> dict[str, Any]:
    """Main entry point: uses GenAI model to classify intent and extract topic dynamically."""
    llm = get_llm()
    prompt = INTENT_LLM_PROMPT.format(user_input=user_input)
    response = llm.invoke([HumanMessage(content=prompt)])
    parsed = _parse_llm_json(response.content)
    
    intent = parsed.get("intent", "").upper()
    print(f"[GENAI INTENT] User Input: '{user_input}' -> Intent: {intent}")

    if intent == "RESEARCH" and parsed.get("clean_topic"):
        clean_topic = parsed.get("clean_topic", user_input)
        return run_research(clean_topic)
    else:
        reply = parsed.get("chat_reply")
        if not reply:
            reply = "Halo! Saya adalah Autonomous Research Agent. Berikan saya topik penelitian atau klasifikasi ML yang ingin Anda teliti (misal: 'stunting classification' atau 'wine quality prediction')."
        return {
            "topic": user_input,
            "phase": "chat",
            "accuracy": 0.0,
            "dataset_found": False,
            "loop_count": 0,
            "training_metrics": {},
            "papers": [],
            "datasets": [],
            "report": "",
            "messages": [AIMessage(content=reply)],
        }


def run_research(topic: str) -> dict[str, Any]:
    get_llm()
    
    initial = {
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


# ---------------------------------------------------------------------------
# GenAI Revision & Follow-up Decision Engine
# ---------------------------------------------------------------------------

REVISION_GENAI_PROMPT = """You are the Senior Research Supervisor and Reasoning Engine.
The user previously completed an autonomous research pipeline:
- Topic: "{topic}"
- Current Model: {model_type}
- Test Accuracy: {accuracy:.2%}
- CV Accuracy: {cv_accuracy:.2%}
- Dataset: {dataset}

Now the user sent this follow-up message: "{revision_request}"

Analyze the user's message using natural language reasoning. Determine what action must be taken:
1. "CHAT_ONLY": The user is asking a question, making a general comment, or discussing without asking to change/rerun anything (e.g. "kenapa modelnya cuma 1?", "apakah perlu diperbaiki?", "jelaskan akurasinya", "terima kasih").
2. "REPORT_ONLY": The user wants to change, expand, edit, or fix sections in the written Markdown report without retraining the ML model (e.g. fix conclusion, rewrite abstract, add methodology discussion).
3. "RETRAIN": The user wants to change, explore, or compare ML models, tune hyperparameters, test multiple algorithms, or change training parameters (e.g. "gunakan 3 model", "bandingkan dengan SVM", "jangan pakai random forest", "coba model lain").
4. "RESEARCH_AGAIN": The user wants to switch topics entirely or do a brand new research from scratch.

Available models for training: "random_forest", "svm", "gradient_boosting".

Respond ONLY with valid JSON in this exact structure:
{{
  "action": "CHAT_ONLY" | "REPORT_ONLY" | "RETRAIN" | "RESEARCH_AGAIN",
  "reasoning": "Brief explanation of your decision",
  "chat_answer": "If action is CHAT_ONLY, provide a clear, helpful, and polite answer in Indonesian addressing user's question directly based on context",
  "retrain_config": {{
    "models_to_train": ["list of models to train from: random_forest, svm, gradient_boosting. If user wants comparison or multiple models, include all 3"],
    "is_comparison": true or false,
    "apply_hyperparameter_tuning": true or false
  }},
  "report_revision_notes": "Specific instructions on what needs to be revised/added in the Markdown report"
}}"""


def run_revision(revision_request: str, previous_result: dict) -> dict:
    """Uses GenAI LLM to understand revision intent, parameters, and actions dynamically."""
    llm = get_llm()
    topic = previous_result.get("topic", "machine learning")
    metrics = previous_result.get("training_metrics", {})
    accuracy = previous_result.get("accuracy", 0.0)
    cv_accuracy = metrics.get("cv_accuracy_mean", 0.0)
    dataset = metrics.get("dataset", "N/A")
    model_type = metrics.get("model_type", "random_forest")

    prompt = REVISION_GENAI_PROMPT.format(
        topic=topic,
        model_type=model_type,
        accuracy=accuracy,
        cv_accuracy=cv_accuracy,
        dataset=dataset,
        revision_request=revision_request,
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    decision = _parse_llm_json(response.content)

    action = decision.get("action", "CHAT_ONLY").upper()
    print(f"[GENAI REVISION] Action: {action} | Reason: {decision.get('reasoning')}")

    if action == "CHAT_ONLY":
        answer = decision.get("chat_answer")
        if not answer:
            answer = f"Terkait riset '{topic}': saat ini model yang digunakan adalah {model_type} dengan akurasi {accuracy:.2%}."
        result = dict(previous_result)
        result["phase"] = "chat"
        result["messages"] = previous_result.get("messages", []) + [AIMessage(content=answer)]
        return result

    elif action == "REPORT_ONLY":
        notes = decision.get("report_revision_notes", revision_request)
        papers = previous_result.get("papers", [])
        datasets = previous_result.get("datasets", [])
        extra_notes = (
            f"REVISION INSTRUCTIONS: {notes}\n\n"
            "Autonomous multi-agent pipeline completed successfully."
        )
        raw = generate_research_report.invoke(
            {
                "topic": topic,
                "papers_json": json.dumps(papers),
                "datasets_json": json.dumps(datasets),
                "training_metrics_json": json.dumps(metrics),
                "extra_notes": extra_notes,
            }
        )
        payload = json.loads(raw)
        report = payload.get("full_report", raw)
        result = dict(previous_result)
        result["report"] = report
        result["phase"] = "revised_report"
        result["messages"] = previous_result.get("messages", []) + [
            AIMessage(content=f"Report berhasil diperbarui berdasarkan permintaan: {revision_request}")
        ]
        return result

    elif action == "RETRAIN":
        retrain_cfg = decision.get("retrain_config", {})
        models_to_train = retrain_cfg.get("models_to_train", ["gradient_boosting", "svm", "random_forest"])
        is_comparison = retrain_cfg.get("is_comparison", len(models_to_train) > 1)
        apply_tuning = retrain_cfg.get("apply_hyperparameter_tuning", False)

        # Make sure models_to_train is not empty and valid
        valid_models = [m for m in models_to_train if m in ("random_forest", "svm", "gradient_boosting")]
        if not valid_models:
            valid_models = ["gradient_boosting", "random_forest"]

        all_metrics = []
        for m_name in valid_models:
            hyperparams = ""
            if apply_tuning:
                if m_name == "gradient_boosting":
                    hyperparams = json.dumps({"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1]})
                elif m_name == "svm":
                    hyperparams = json.dumps({"clf__C": [0.5, 1, 2], "clf__kernel": ["rbf", "linear"]})
                else:
                    hyperparams = json.dumps({"clf__n_estimators": [100, 200], "clf__max_depth": [None, 10]})

            print(f"[GENAI RETRAIN] Training model: {m_name} (tuning={apply_tuning})...")
            m_res = run_training(
                task_description=f"Retraining {m_name} for {topic}",
                dataset_topic=topic,
                model_type=m_name,
                hyperparams_json=hyperparams,
            )
            all_metrics.append(m_res)

        best = max(all_metrics, key=lambda x: x["test_accuracy"])
        
        if is_comparison or len(all_metrics) > 1:
            comparison_lines = ["| Model | Test Accuracy | CV Accuracy | Best Params |",
                                "|-------|--------------|-------------|-------------|"]
            for m in all_metrics:
                marker = " ⭐" if m["model_type"] == best["model_type"] else ""
                comparison_lines.append(
                    f"| `{m['model_type']}`{marker} | **{m['test_accuracy']:.2%}** | {m['cv_accuracy_mean']:.2%} | `{json.dumps(m['best_params'])}` |"
                )
            comparison_table = "\n".join(comparison_lines)
            
            best_metrics = dict(best)
            best_metrics["model_comparison"] = all_metrics
            
            notes = decision.get("report_revision_notes", "")
            extra_notes = (
                f"REVISION: Model comparison requested: {revision_request}\n\n"
                f"## Model Comparison & Benchmark\n\n{comparison_table}\n\n"
                f"**Selected Best Model: `{best['model_type']}` with {best['test_accuracy']:.2%} test accuracy.**\n\n"
                f"{notes}\n\n"
                "Autonomous multi-agent pipeline completed successfully."
            )
            
            summary_parts = [f"{'⭐ ' if m['model_type'] == best['model_type'] else ''}{m['model_type']}: {m['test_accuracy']:.2%}" for m in all_metrics]
            chat_msg = f"Perbandingan {len(all_metrics)} model selesai:\n" + "\n".join(summary_parts) + f"\nModel terbaik: {best['model_type']} ({best['test_accuracy']:.2%})"
        else:
            best_metrics = best
            notes = decision.get("report_revision_notes", "")
            extra_notes = (
                f"REVISION: Retrained with `{best['model_type']}`: {revision_request}\n\n"
                f"{notes}\n\n"
                "Autonomous multi-agent pipeline completed successfully."
            )
            chat_msg = f"Model berhasil dilatih ulang menggunakan {best['model_type']} (Akurasi: {best['test_accuracy']:.2%})."

        papers = previous_result.get("papers", [])
        datasets = previous_result.get("datasets", [])

        raw = generate_research_report.invoke(
            {
                "topic": topic,
                "papers_json": json.dumps(papers),
                "datasets_json": json.dumps(datasets),
                "training_metrics_json": json.dumps(best_metrics),
                "extra_notes": extra_notes,
            }
        )
        payload = json.loads(raw)
        report = payload.get("full_report", raw)

        result = dict(previous_result)
        result["training_metrics"] = best_metrics
        result["accuracy"] = best["test_accuracy"]
        result["report"] = report
        result["phase"] = "revised_retrain"
        result["messages"] = previous_result.get("messages", []) + [AIMessage(content=chat_msg)]
        return result

    else:
        # RESEARCH_AGAIN
        print(f"[GENAI REVISION] Full restart for topic: {topic}")
        return run_research(topic)