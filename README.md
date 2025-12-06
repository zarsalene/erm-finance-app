# ERM Finance App

An elegant, interactive web front-end and API for Empirical Risk Minimization (ERM) based portfolio risk analysis.

Developed for Team ESSECT — University 2025 (Developed By Arsalene Zbidi)

---

## Table of Contents

- [Overview](#overview)  
- [Features](#features)  
- [Project Structure](#project-structure)  
- [Quick Start](#quick-start)  
- [API](#api)  
- [Example Requests](#example-requests)  
- [Frontend](#frontend)  
- [Data & Models](#data--models)  
- [Development Notes](#development-notes)  
- [Contributing](#contributing)  
- [License](#license)  
- [Attribution](#attribution)

---

## Overview

ERM Finance App provides a beautiful UI and an accompanying API to analyze portfolio risk using machine learning models trained with an Empirical Risk Minimization approach. The frontend offers an interactive control panel to set portfolio features and visualize model outputs. The backend exposes a `/predict` endpoint that returns a risk level, probabilities, confidence, feature contributions, and AI-driven recommendations.

---

## Features

- Sleek, responsive UI with animated visuals and charts.
- Predictive API endpoint returning risk classification and confidence.
- Probability distribution chart and feature analysis to explain model outputs.
- Lightweight static frontend (`Front/index.html`) and FastAPI-compatible backend (`API/Api.py`).
- Ready for local development and simple deployment.

---

## Project Structure

- `Front/` — Static frontend (HTML, CSS, JS). Open `Front/index.html` to use the app.
- `API/` — Backend API code (FastAPI/Flask style; `Api.py`).
- `datageneration/` — Data generation scripts.
- `*.csv` — Historical datasets used for model training and demonstrations.
- `model_metadata.json` — Model metadata and versioning info.
- `requirements.txt` — Python dependencies (for backend).
- `Riskminvenv/` — Optional included venv (if present).

---

## Quick Start

Prerequisites: Python 3.10+ recommended, Node not required.

1) (Optional) Back up the repo and open a PowerShell terminal in the repo root.

2) Activate the included virtual environment (if you want to use the provided one):
```powershell
# If you want to use the existing virtualenv
[Activate.ps1](http://_vscodecontentref_/4)