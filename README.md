# 📚 Smart Library Assistant

A clean, unified application built to satisfy all core criteria for the Smart Library Assistant system evaluation. The project seamlessly integrates Computer Vision (CV), Natural Language Processing (NLP/RAG), and Predictive Machine Learning (ML) into a single interactive dashboard.

---

## 📋 Exam Requirement Mapping

The application implements all components outlined in the descriptive evaluation criteria:

* **Requirement (i) & (a) — Book-Cover Identification (CV):** Powered by `easyocr`. It processes scanned cover images or photographs, extracts the raw embedded text, and parses out critical book identifier tokens (Title/Author).
* **Requirement (ii) & (b) — Context-Aware Q&A (RAG):** Built using `LangChain` and `ChromaDB`. It limits the model's knowledge boundaries strictly to the library's internal catalog database, deliberately ignoring generic open-web knowledge to prevent hallucinations.
* **Requirement (iii) & (c) — Demand Prediction (ML Paradigm):** Implements a Supervised Machine Learning classification framework using `scikit-learn` (Random Forest Classifier). It leverages key features like *Genre*, *Monthly Borrowing Frequency*, and *Current Stock Levels* to project high-demand book inventory needs.
* **Requirement (iv) — Dynamic Learning System:** Designed so that when a new catalog document or spreadsheet is uploaded directly through the UI, the internal vector storage updates automatically without requiring a system restart.

---

## ⚙️ Setup and Installation

Follow these steps to run the application locally:

### 1. Clone the Project
```bash
git clone [https://github.com/your-username/smart-library-assistant.git](https://github.com/your-username/smart-library-assistant.git)
cd smart-library-assistant