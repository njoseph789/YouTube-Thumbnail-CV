# Face detection results

**Use `full_run/faces_final.csv`**: face boxes for all 18,768 thumbnails in `data/raw`.
`faces_final.csv` in this folder is the earlier 100-image subset run and should not be used for training or evaluation.

Columns: image, x, y, w, h, cx, cy (normalized 0-1), conf, votes, models, p_real, is_real, face_idx, channel, video_id.
- `is_real` = 1 for real faces, 0 for cartoon/stylized faces. Filter on it to choose "any face" or "real face only".
- `votes` = number of detectors that agreed; boxes with 2 votes are the uncertain ones.

Why the pipeline is built this way: see `DECISIONS.md`.
