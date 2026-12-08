---
title: Road Damage Detection YOLO11
emoji: 🛣️
colorFrom: gray
colorTo: blue
sdk: docker
pinned: false
app_port: 7860
---

# Road Damage Detection — YOLO11 API

FastAPI backend for the Vercel frontend. See `app.py`.

Endpoints:
- `GET /health`
- `POST /predict` — multipart `file`, `model=yolo11n|yolo11s`, `conf=0.25`

Upload trained weights to `models/yolo11n-road.pt` and `models/yolo11s-road.pt`.
