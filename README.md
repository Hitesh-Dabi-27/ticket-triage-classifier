# Support Ticket Auto-Triage Classifier

End-to-end multi-class support ticket classification service built with **Python, Scikit-learn (TF-IDF + Logistic Regression), and Flask**, featuring a built-in **Ticket Triage Studio** web UI and confidence-based human review fallback (`Needs Review`).

## Features
- **4-Class Classification:** Routes tickets into `Billing`, `Bug`, `Account`, and `Feature`.
- **Confidence Thresholding:** Flags low-confidence predictions (`< 0.40`) as `Needs Review`.
- **Developer Web UI (`GET /`):** Interactive triage console with sample presets, confidence bar, latency readout, and raw JSON output.
- **REST Inference API (`POST /predict`):** Accepts JSON payloads and returns `predicted_label`, `raw_label`, and `confidence`.

## Quick Start
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
python app.py
