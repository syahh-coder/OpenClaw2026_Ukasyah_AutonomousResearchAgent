# Sesuaikan 'graph' dengan nama variabel dari hasil .compile() di file agent.py kamu
# Misalnya: from agent import app_agent as graph
from agent import research_app as graph

def run_debug():
    print("🚀 Memulai investigasi Agen LangGraph...\n")
    inputs = {"topic": "wine quality classification"}
    
    # config untuk mencegah infinite loop (maksimal 10 putaran)
    config = {"recursion_limit": 10} 
    
    try:
        # Gunakan .stream() untuk mencetak log setiap kali agen selesai berpikir
        for output in graph.stream(inputs, config=config):
            for node_name, node_state in output.items():
                print(f"=== 📍 AGEN AKTIF: {node_name} ===")
                
                # Coba cetak pesan terakhir biar ketahuan dia lagi ngapain
                if "messages" in node_state and len(node_state["messages"]) > 0:
                    pesan = node_state["messages"][-1].content
                    # Cetak 200 karakter pertama saja biar terminal gak kepanjangan
                    print(f"Output/Aksi: {pesan[:200]}...\n")
                else:
                    print(f"State diupdate: {list(node_state.keys())}\n")
                    
    except Exception as e:
        print(f"\n❌ ERROR TERJADI ATAU LOOP TERHENTI: {e}")

if __name__ == "__main__":
    run_debug()