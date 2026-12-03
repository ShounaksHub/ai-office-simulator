<div align="center">
  <img src="docs/assets/office-banner.svg" alt="AI Office Simulator Banner" width="100%" />
  <br /><br />
  <p>
    <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/FastAPI-OpenEnv-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/Docker-Reproducible-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
    <img src="https://img.shields.io/badge/HF_Spaces-Ready-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace Spaces" />
  </p>
</div>

---

## 🧠 Overview

**AI Office Simulator** is a containerized **OpenEnv** reinforcement-learning and agent-evaluation environment for realistic office workflows: email classification, priority triage, and response drafting — built to be deployed and reproduced via **Docker** and **Hugging Face Spaces**.

<div align="center">
  <img src="docs/assets/openenv-demo.gif" alt="AI Office Simulator RL Episode Demo" width="85%" />
</div>

---

## 🔄 OpenEnv RL Loop

<div align="center">
  <img src="docs/assets/rl-loop.svg" alt="Observation Action Reward Loop" width="100%" />
</div>

| Component | File | Role |
| :--- | :--- | :--- |
| **Environment Core** | `env.py`, `tasks.py` | Manages Easy (classification), Medium (reply), and Hard (multi-task workflow) episodes |
| **Grader** | `grader.py` | Computes positive rewards for accurate triage and penalties for wrong actions, repetition, or inefficiency |
| **API Server** | `api.py`, `server/app.py`, `app.py` | FastAPI + Uvicorn HTTP endpoints for `/reset`, `/step`, and inference |
| **Inference Runner** | `inference.py` | Evaluates LLM / agent policies against the simulator |

---

## 🚀 Quick Start

### Run with Docker
```bash
docker build -t ai-office-env .
docker run -p 7860:7860 ai-office-env
```

### Run Locally (Python)
```bash
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

For local API exploration, open `http://localhost:8000/docs` (Docker: `http://localhost:7860/docs`). Call `POST /reset` before `/step` or `/state`; the API initializes its environment during reset. The environment is shared within the server process, so this interface is intended for sequential local evaluation rather than isolated concurrent sessions.
