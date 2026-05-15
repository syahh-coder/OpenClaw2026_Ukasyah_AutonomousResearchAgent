import operator
from typing import Annotated, TypedDict, Union, Sequence
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END

# --- STEP 1: DEFINISI TOOLS ---
@tool
def scholar_search_api(query: str):
    """Mencari referensi ilmiah di Google Scholar (Researcher Tool)."""
    return f"Hasil riset untuk {query}: Ditemukan 3 paper relevan tentang algoritma otonom."

@tool
def code_interpreter(task: str):
    """Menjalankan script Python untuk training model (Coding Tool)."""
    return f"Eksekusi {task} selesai: Akurasi model 92.1%, loss 0.05."

@tool
def report_generator(content: str):
    """Menyusun teks menjadi format jurnal ilmiah (Writer Tool)."""
    return f"Draft Paper: [Abstrak: {content[:50]}...] Berhasil dibuat."

# --- STEP 2: DEFINISI STATE & AGENT CREATOR ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next_agent: str

def create_agent(llm, tools):
    """Fungsi helper untuk mengikat tools ke LLM."""
    return llm.bind_tools(tools)

llm = ChatOpenAI(model="gpt-4o", temperature=0)

# --- STEP 3: DEFINISI NODES ---
def researcher_node(state: AgentState):
    agent = create_agent(llm, [scholar_search_api])
    # Kita tambahkan instruksi sistem agar dia tahu identitasnya
    prompt = [SystemMessage(content="Kamu adalah Senior Researcher.")] + state['messages']
    result = agent.invoke(prompt)
    return {"messages": [result], "next_agent": "coordinator"}

def coding_node(state: AgentState):
    agent = create_agent(llm, [code_interpreter])
    prompt = [SystemMessage(content="Kamu adalah AI Engineer.")] + state['messages']
    result = agent.invoke(prompt)
    return {"messages": [result], "next_agent": "coordinator"}

def writer_node(state: AgentState):
    agent = create_agent(llm, [report_generator])
    prompt = [SystemMessage(content="Kamu adalah Science Writer.")] + state['messages']
    result = agent.invoke(prompt)
    return {"messages": [result], "next_agent": "coordinator"}

def coordinator_node(state: AgentState):
    system_msg = SystemMessage(content="""Kamu adalah Koordinator Lab. Analisis riwayat chat:
    1. Jika butuh cari data/paper -> RESEARCHER.
    2. Jika data ada & butuh coding/training -> CODING.
    3. Jika semua beres & butuh laporan final -> WRITER.
    4. Jika sudah ada paper final -> FINISH (balas dengan kata FINISH).""")
    
    messages = [system_msg] + state['messages']
    response = llm.invoke(messages)
    
    content = response.content.upper()
    if "RESEARCHER" in content: goto = "researcher"
    elif "CODING" in content: goto = "coding"
    elif "WRITER" in content: goto = "writer"
    else: goto = "end"
        
    return {"messages": [response], "next_agent": goto}

# --- STEP 4: MEMBANGUN GRAPH ---
def get_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("coordinator", coordinator_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("coding", coding_node)
    workflow.add_node("writer", writer_node)

    workflow.set_entry_point("coordinator")

    workflow.add_conditional_edges(
        "coordinator",
        lambda x: x["next_agent"],
        {
            "researcher": "researcher",
            "coding": "coding",
            "writer": "writer",
            "end": END
        }
    )

    workflow.add_edge("researcher", "coordinator")
    workflow.add_edge("coding", "coordinator")
    workflow.add_edge("writer", "coordinator")

    return workflow.compile()

# Export mesin graph
research_app = get_graph()