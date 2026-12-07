AutoPainter Studio — Eğitilmiş AI Model Klasörü
===============================================

1) 👑 Usta Ressam (İnsan Gibi — 128×128 Uzman Modeller)
   Google Colab'da `train_master_artist_colab.ipynb` notebook'unu çalıştırıp
   eğittiğiniz uzman ağırlıklarını bu klasöre (`models/`) koyun:

     models/master_portrait.pt   (Portre / Yüz Uzmanı)
     models/master_landscape.pt  (Manzara / Arka Plan Uzmanı)
     models/master_anime.pt      (Anime / İllüstrasyon Uzmanı)
     models/master_base.pt       (Opsiyonel Ortak Temel Model)

   AutoPainter Studio bu dosyaları otomatik algılar ve `👑 Usta Ressam` kartında ✓ ile gösterir.
   Henüz eğitilmeyen dallarda mevcut `artist_transformer.pt` + GPU akış motoruyla çalışmaya devam eder!

2) 🧠 Klasik AI Ressam (64×64 Paint Transformer++ — Mona Lisa Motoru)
   `train_artist_transformer_colab.ipynb` çıktısı:
     models/artist_transformer.pt

3) 🎯 Semantik İnsan / Arka Plan Ayırıcı (Otomatik önbellek)
     models/yolov8n-seg.pt
