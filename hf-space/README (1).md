# Models

- `yolo11n-road.pt` — from Daniyal's upload `RDD2022_YOLO11n_best.pt` (5.3 MB)
- `yolo11s-road.pt` — from Daniyal's upload `RDD2022_YOLO11s_best_0_201x.pt` (19 MB)

These are loaded by `../app.py` as `models/yolo11n-road.pt` / `models/yolo11s-road.pt`.
Do not replace them with COCO-pretrained weights — those will not detect D00–D40.
