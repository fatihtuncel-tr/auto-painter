AutoPainter Studio — Pre-Trained AI Models Folder / Eğitilmiş AI Model Klasörü
==============================================================================

Quick 1-Click Download / Tek Tıkla Hazır Modelleri İndir:
  Run `python download_models.py` (or double-click `modelleri_indir.bat`)
  to automatically download and SHA-256 verify the official pre-trained weights
  from GitHub Releases (`v1.0.0`):

  1) Paint Transformer++ (64x64 — Mona Lisa Ultra & AI v2 Ultra):
       models/artist_transformer.pt   (~19.4 MB)

  2) Master Artist Specialists (128x128 — Human-Like Choreography):
       models/master_portrait.pt      (~57.6 MB — Portrait / Face Specialist)
       models/master_anime.pt         (~57.6 MB — Anime / Illustration Specialist)
       models/master_landscape.pt     (Optional — train via Colab notebook)
       models/master_base.pt          (Optional shared base checkpoint)

  3) Semantic Person / Background Segmentation (Auto-cached by ultralytics):
       models/yolov8n-seg.pt

Or train your own weights on free Google Colab GPUs using:
  - `train_artist_transformer_colab.ipynb`
  - `train_master_artist_colab.ipynb`
