# SATQuery AI 🛰️

**Ask the question, not the algorithm.**  
An agentic Vision-Language and deterministic GIS engine for natural language analysis of Sentinel-1 (SAR) and Sentinel-2 (Optical) satellite imagery.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

![SATQuery AI Hero Reasoning Overlay](outputs/hero_reasoning_overlay.png)
*Example: Multi-step spatial reasoning locating candidate water bodies and nearby structural changes using Sentinel-2 imagery.*

---

## Why SATQuery AI?
Most Earth Observation workflows force users to jump between GIS tools, spectral band math (NDWI), and black-box LLMs that hallucinate coordinates. **SATQuery AI** enforces a three-stage verified pipeline:

> **AI Understands** (Query planning) ⟶ **GIS Computes** (Exact raster/vector math) ⟶ **GeoReason Verifies** (Schema & CRS validation)

### Quick Start
```bash
git clone [https://github.com/Girish3012-AD/SATQUERY_AI.git](https://github.com/Girish3012-AD/SATQUERY_AI.git)
cd SATQUERY_AI
pip install -r requirements.txt
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000
<img width="1892" height="1014" alt="Screenshot 2026-12-24 102101" src="https://github.com/user-attachments/assets/4e2e562e-b68a-4d4a-aa32-35b0a32ec1eb" />
<img width="1892" height="1014" alt="Screenshot 2026-12-24 102101" src="https://github.com/user-attachments/assets/5482df30-5a37-4716-886d-35e7e890a606" />
