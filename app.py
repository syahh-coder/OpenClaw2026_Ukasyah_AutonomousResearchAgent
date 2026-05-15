from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from langchain_core.messages import HumanMessage
from agent import research_app  # Import graph dari agent.py

app = FastAPI(title="Autonomous Lab Multi-Agent API")

class LabRequest(BaseModel):
    topic: str

@app.post("/run_lab")
async def handle_research(request: LabRequest):
    try:
        # Input awal dari user
        inputs = {"messages": [HumanMessage(content=f"Lakukan riset lengkap tentang: {request.topic}")]}
        
        # Jalankan graph (siklus otonom)
        # Kita pakai invoke() untuk menunggu sampai selesai (FINISH)
        final_state = research_app.invoke(inputs)
        
        # Ambil pesan terakhir dari tim agen
        report = final_state["messages"][-1].content
        
        return {
            "status": "Success",
            "topic": request.topic,
            "final_result": report
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "Autonomous Lab API is Online!"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)