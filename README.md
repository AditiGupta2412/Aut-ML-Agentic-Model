# AutoBench – Glass-Box Agentic AI System

AutoBench is an agentic AI pipeline that takes a document or text, works out which NLP task is needed, picks the right tool, runs it and explains every step along the way. The whole pipeline is "glass-box": you can watch its state live, pause it, override its decisions and approve the output before it is finalised.

## Features

- **Flexible input** – plain text, PDF and Word documents
- **Automatic task detection** – decides which analysis the input needs
- **Tool selection** – chooses from text classification, sentiment analysis, named-entity recognition, topic modelling and general analysis
- **Live pipeline state** – progress streamed to the dashboard over WebSockets
- **Human in the loop** – pause, resume or abort a run, override the chosen task or tool, and approve a draft before the final result
- **Export** – download results as JSON or PDF

## Tech stack

- **Backend:** Python, FastAPI, Uvicorn, WebSockets, Pydantic
- **NLP / ML:** Hugging Face Transformers, PyTorch, spaCy, scikit-learn, NLTK
- **Documents:** PyMuPDF, python-docx

## Project structure

```
backend/
├── main.py        # FastAPI app
├── config.py      # Settings
├── routes/        # Pipeline REST API and WebSocket routes
├── Service/       # Pipeline orchestrator, state and WebSocket managers
├── modules/       # Input handling, preprocessing, task detection, tool selection, execution, output and export
├── tools/         # Classifier, sentiment, NER, topic modelling, general analyzer
└── schemas/       # Pydantic models
setup.py           # Downloads models and sets up the environment
requirements.txt
```

## Getting started

```bash
pip install -r requirements.txt
python setup.py          # downloads the required models
cd backend
uvicorn main:app --reload
```

Then open http://localhost:8000 for the dashboard, or http://localhost:8000/docs for the API.

## Main API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/start` | Start a pipeline run |
| GET | `/{session_id}/state` | Current pipeline state |
| POST | `/{session_id}/pause` · `/resume` · `/abort` | Control a run |
| POST | `/{session_id}/override/task` · `/override/tool` | Override the agent's choice |
| GET / POST | `/{session_id}/draft` · `/draft/approve` | Review and approve the draft |
| GET | `/{session_id}/export/json` · `/export/pdf` | Export results |

## Author

**Aditi Gupta** – [LinkedIn](https://www.linkedin.com/in/aditi-gupta-0a5b74284/)
