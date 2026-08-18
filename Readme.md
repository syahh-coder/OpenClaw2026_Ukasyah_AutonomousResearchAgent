# 🤖 AutoResearch.ai: Autonomous AI Research Agent

<p align="center">
  <img src="assets/multi_agent_flow_overview.svg" width="900"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Event-AgentHon_2026-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Status-Live-success?style=for-the-badge"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat"/>
  <img src="https://img.shields.io/badge/Node.js-v20+-green?style=flat"/>
  <img src="https://img.shields.io/badge/Framework-LangGraph-orange?style=flat"/>
  <img src="https://img.shields.io/badge/Frontend-React.js-cyan?style=flat"/>
</p>

<p align="center">
  🔗 <b>Live Demo:</b> <a href="https://ai.ukasyah.web.id">https://ai.ukasyah.web.id</a>
</p>

---

# 📌 About The Project

**AutoResearch.ai** adalah sistem **Autonomous Multi-Agent AI Research Assistant** yang dirancang untuk membantu mahasiswa, peneliti pemula, dan AI engineer dalam mempercepat proses riset Machine Learning secara otomatis.

Sistem ini mampu:
- melakukan literature review,
- mencari dataset relevan,
- menghasilkan kode eksperimen AI,
- hingga menyusun draft paper akademik secara otomatis menggunakan workflow berbasis agent.

---

# ✨ Main Features

## 🧠 Multi-Agent Orchestration
Menggunakan **LangGraph** untuk mengatur komunikasi dan alur kerja antar AI Agent secara dinamis.

## 📚 Autonomous Literature Review
Agent dapat:
- mencari paper terbaru,
- merangkum isi penelitian,
- mengekstrak insight penting secara otomatis.

## 📊 Dataset & Code Discovery
Sistem dapat:
- mencari dataset relevan (via Kaggle API),
- membuat draft kode machine learning,
- mendukung Deep Learning & Transfer Learning.

## 📝 Automated Academic Drafting
Menghasilkan draft proposal atau paper penelitian berdasarkan hasil eksplorasi agent.

---

# 🧩 Workflow Architecture

<p align="center">
  <img src="assets/agent_tools_detail.svg" width="950"/>
</p>

## Hierarchy Agent System

### 1. Coordinator Agent
- Mengatur workflow state
- Mendelegasikan task antar agent
- Mengontrol proses reasoning

### 2. Researcher Agent
- Mencari paper penelitian
- Mengambil dataset
- Mengumpulkan referensi

### 3. Coder Agent
- Menghasilkan kode Machine Learning
- Menjalankan training model
- Mengevaluasi performa model
- Melakukan autonomous experimentation & iteration

### 4. Writer Agent
- Menyusun hasil penelitian
- Membuat draft paper/proposal
- Menghasilkan laporan Markdown/LaTeX
- Merangkum hasil eksperimen

---

# 🎯 Problem Statement

Banyak mahasiswa dan peneliti pemula mengalami kesulitan dalam:
- mencari referensi penelitian,
- menemukan dataset yang relevan,
- memahami implementasi model AI,
- serta menyusun draft penelitian.

AutoResearch.ai hadir untuk membantu mempercepat seluruh proses tersebut menggunakan pendekatan Autonomous Multi-Agent System.

---

# 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Agent Framework | LangGraph |
| Backend | FastAPI |
| Frontend | React.js + Vite |
| Styling | Tailwind CSS |
| Language | Python & TypeScript |
| AI Model | Gemini API |
| Search Engine | SerpAPI |
| Deployment | Cloudflare Tunnel (Ingress) + Uvicorn + Python http.server |

---

# 📋 Prerequisites

Pastikan sistem Anda telah memiliki:

- Node.js v20+
- Python 3.10+
- Google Gemini API Key
- SerpAPI Key
- Kaggle API Credentials (`KAGGLE_USERNAME` & `KAGGLE_KEY`)

---

# ⚡ Quick Start (Local Development)

## 1️⃣ Backend Setup

Repository:
https://github.com/syahh-coder/OpenClaw2026_Ukasyah_AutonomousResearchAgent

```bash
# Clone repository
git clone https://github.com/syahh-coder/OpenClaw2026_Ukasyah_AutonomousResearchAgent.git

# Masuk folder
cd OpenClaw2026_Ukasyah_AutonomousResearchAgent

# Buat virtual environment
python -m venv venv

# Activate environment

# Linux/Mac
source venv/bin/activate

# Windows
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 🔑 Backend Environment Variables

Copy `.env.example` jadi `.env`, lalu isi:

```env
GOOGLE_API_KEY=your_google_ai_studio_key_here
SERPAPI_API_KEY=your_serpapi_key_here
KAGGLE_USERNAME=your_kaggle_username_here
KAGGLE_KEY=your_kaggle_api_key_here
```

### ▶️ Run Backend

```bash
python app.py
```

Backend berjalan di: `http://localhost:5000`
Swagger API Docs: `http://localhost:5000/docs`

---

## 2️⃣ Frontend Setup

Repository:
https://github.com/syahh-coder/OpenClaw2026_Ukasyah_Client-side

```bash
# Clone repository
git clone https://github.com/syahh-coder/OpenClaw2026_Ukasyah_Client-side.git

# Masuk folder
cd OpenClaw2026_Ukasyah_Client-side

# Install dependencies
npm install
```

### 🔑 Frontend Environment Variables

```env
VITE_API_BASE_URL=http://localhost:5000
```

### ▶️ Run Frontend

```bash
# Build project
npm run build

# Run production server
npx serve -s dist -l 3000
```

Frontend berjalan di: `http://localhost:3000`

---

# 🚀 Production Deployment

Project ini live di **https://ai.ukasyah.web.id**, di-host langsung di laptop lama (home server) — **tanpa Nginx/Apache** dan tanpa expose port publik.

**Arsitektur singkat:**

```
User Browser → Cloudflare Edge → Cloudflare Tunnel → Frontend (localhost:3000) & Backend (localhost:5000)
```

Cloudflare Tunnel bertindak sebagai *ingress controller*: dia yang urus routing per-path (`/api/*` → backend, sisanya → frontend) sekaligus kasih HTTPS otomatis. Frontend di-serve pakai `python3 -m http.server`, backend jalan via `uvicorn`. Kombinasi ini dipilih karena lebih ringan buat hardware bekas dibanding setup Nginx + SSL manual, dan trafik ga langsung ke-expose ke internet (proteksi tambahan dari edge Cloudflare).

👉 Buat coba langsung, cukup buka **https://ai.ukasyah.web.id**.

---

# 🚀 Future Improvements

- Real-time arXiv monitoring
- Multi-paper citation generation
- PDF export for generated paper
- RAG memory integration
- Experiment auto-benchmarking
- Multi-model comparison

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Developer

Developed for **AgentHon 2026**

### Ukasyah
- S1 Teknik Komputer — Telkom University
- Research Assistant at MBC Laboratory

---

<p align="center">
  Made with 💻 and ☕ for advancing AI Research
</p>
