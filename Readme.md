# OpenClaw2026_Ukasyah_AutonomousResearchAgent

## 📌 Deskripsi Proyek
**Autonomous Research Agent** adalah sistem Multi-Agent otonom yang dirancang untuk melakukan siklus riset teknis secara mandiri. Sistem ini dibangun menggunakan **LangGraph** untuk memastikan *reasoning* yang kuat dan **Autonomous Loop** yang stabil tanpa intervensi manusia.

## 🏗️ Arsitektur Sistem (Technical Explanation)
Proyek ini mengimplementasikan pola **Supervisor-Worker** yang membagi tugas ke 4 agen spesialis:
1. **Coordinator (Supervisor):** Mengatur alur logika dan pengambilan keputusan (Decision Making).
2. **Researcher Agent:** Bertanggung jawab atas pencarian data literatur melalui `scholar_search_api`.
3. **Coding Agent:** Melakukan simulasi teknis dan eksekusi algoritma melalui `code_interpreter`.
4. **Writer Agent:** Melakukan sintesis informasi menjadi output laporan final melalui `report_generator`.

Sistem ini berjalan di atas **FastAPI** yang memungkinkan integrasi mudah dengan sistem eksternal melalui REST API.