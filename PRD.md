Mantap, Ukasyah! Penambahan **Kaggle API** adalah nilai plus besar karena menunjukkan agen kamu benar-benar berinteraksi dengan sumber data *real-world*, bukan sekadar teks. Juri pasti suka ini.

Berikut adalah revisi **PRD** (atau konten **[README.md](http://README.md)**) yang sudah diperbarui dengan detail API dan integrasi Kaggle:

---

# 📄 Product Requirements Document (PRD) - Updated

**Project Name:** Autonomous Research Agent

**Developer:** Ukasyah (Solo)

**Version:** 1.1 (Integration with Kaggle & Real-world APIs)

---

## 1. System Architecture & Tech Stack (Judging Criteria - 20%)

* **Orchestrator:** LangGraph (StateGraph)

* **Framework:** LangChain

* **Backend API:** FastAPI

* **AI Model:** **GPT-4o (OpenAI API)** – Berperan sebagai otak *reasoning* utama.

* **Data & Research APIs:**

* **SerpAPI (Google Scholar):** Digunakan untuk mencari publikasi ilmiah terbaru.

* **Kaggle API:** Digunakan untuk mencari dan memvalidasi ketersediaan dataset yang relevan secara otomatis.

* **Python REPL:** Lingkungan eksekusi lokal untuk simulasi *coding* dan evaluasi model.

---

## 2. Core Features & Agent Roles (Judging Criteria - 30%)

Sistem menggunakan pola **Supervisor-Worker** dengan pembagian tugas sebagai berikut:

| Agent Role | Responsibility | Key API / Tool Call |

| --- | --- | --- |

| **Coordinator** | Mengelola alur kerja dan memvalidasi apakah tugas sudah tuntas. | *Internal Logic* |

| **Researcher** | Mencari paper ilmiah dan **mencari dataset publik**. | **SerpAPI** & **Kaggle API** |

| **Coding/Trainer** | Membuat script Python, melakukan training, dan evaluasi. | **Python REPL** (Scikit-Learn) |

| **Writer** | Menyusun draf paper final dalam format Markdown. | *Template Generator* |

---

## 3. Tool Usage & API Integration Detail

Agar juri paham bagaimana agen kamu bekerja secara teknis, berikut detail fungsinya:

* **Kaggle API Integration:** * Agen Researcher akan memanggil `kaggle datasets list -s [topic]` untuk memastikan dataset yang disarankan dalam riset benar-benar tersedia.

* Hal ini mencegah agen memberikan saran dataset yang "halusinasi".

* **SerpAPI (Google Scholar):**  *Agen akan melakukan* scraping* terstruktur pada metadata paper (judul, sitasi, abstrak) untuk menentukan metodologi ML terbaik.

* **OpenAI API (GPT-4o):**

 *Berfungsi sebagai* Function Caller* yang memutuskan parameter apa yang dikirim ke Kaggle API atau SerpAPI berdasarkan kebutuhan riset.

---

## 4. The Autonomous Loop Logic (Kunci Kemenangan - 30%)

Otonomi penuh tanpa intervensi manusia:

1. **Phase 1:** Coordinator memerintahkan Researcher mencari topik.

2. **Phase 2:** Researcher memberikan daftar paper (via SerpAPI) dan dataset (via Kaggle API).

3. **Phase 3:** Coding Agent mencoba menjalankan training.

4. **Phase 4 (The Loop):** * **Kondisi A:** Jika Kaggle API tidak menemukan dataset yang cocok, Coordinator memerintahkan Researcher untuk mengganti *keyword* atau mencari topik alternatif.

* **Kondisi B:** Jika akurasi model < 80%, Coordinator memerintahkan Researcher mencari teknik *hyperparameter tuning* lain dari literatur.

5. **Phase 5:** Writer menyusun laporan setelah metrik terpenuhi.

---

## 5. Timeline Update (Final Sprint)

* **13.00 - 14.30:** Implementasi `KaggleTools` dan `SerpTools` di dalam `agent.py`.

* **14.30 - 16.00:** Testing **Autonomous Loop** (Simulasi skenario: Dataset tidak ditemukan -> Agen cari lagi otomatis).

* **16.00 - 18.00:** Finalisasi API FastAPI dan integrasi hasil ke Markdown.

* **Sisa Waktu:** Fokus ke **Video Demo** dan **Pitch Deck**.

