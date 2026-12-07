<div align="center">

# 🎨 AutoPainter Studio

**Roblox Çizim Oyunları, MS Paint ve Tarayıcı Tuval Uygulamaları için Yapay Zeka Destekli, İnsan Eli Hissiyatında Otomatik Ressam**

[![Türkçe](https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-e11d48?style=for-the-badge)](README.md)
[![English](https://img.shields.io/badge/Language-English-0284c7?style=for-the-badge)](README.en.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078d6?style=flat-square&logo=windows&logoColor=white)
![PyTorch CUDA](https://img.shields.io/badge/AI%20Engine-PyTorch%20%2F%20CUDA-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%2B%20NumPy-5c3ee8?style=flat-square&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)

*Yatay yazıcı gibi satır satır tarayan botların aksine; tuvali **kalın alt boyadan ince mikro detaylara** doğru kavisli Bézier fırça darbeleri, yarı saydam opaklık geçişleri (glazing) ve insan ressam koreografisiyle boyayan gelişmiş Windows masaüstü aracı.*

</div>

---

## 🏆 Roblox Çizim Yarışmasında 1.'lik Başarısı & Gerçek Çıktılar

**AutoPainter Studio**, Roblox çizim oyunlarında (DMPgram / Draw Me / Free Draw / Speed Draw / Starving Artists vb.) insan eliyle boyanmış hissiyatı veren çok katmanlı kavisli fırça motoruyla **haftalık liderlik tablosunda 1. sıraya** yerleşmiştir:

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/roblox-leaderboard-rank1.jpg" alt="Roblox DMPgram Liderlik Tablosu 1. Sıra" width="100%"/>
      <br/>
      <sub><b>🏆 Roblox DMPgram — Haftalık Liderlik Tablosu #1 (1.934 ♥ Beğeni)</b><br/>
      İzleyicilerden <i>"This is amazing!"</i> yorumları ve yüzlerce beğeniyle zirvede.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/roblox-train-painting.jpg" alt="Roblox İçi Buharlı Tren ve Sonbahar Dağları Tablosu" width="100%"/>
      <br/>
      <sub><b>🚂 Gerçek Roblox Oyun İçi Çizim Örneği</b><br/>
      Kalın → orta → ince kavisli fırça geçişleriyle boyanmış sonbahar dağları, nehir ve buharlı tren tablosu.</sub>
    </td>
  </tr>
</table>

---

## 🧠 Aşama Aşama Boyama Mantığı & "Mona Lisa Metodu"

Klasik otomatik çizim botları görseli bir yazıcı gibi soldan sağa düz çizgilerle tarar; bu hem yapay görünür hem de renk sınırlarında tırtıklı basamaklar ve beyaz boşluklar bırakır.

**AutoPainter Studio**'nun **Mona Lisa Metodu (`AI Ressam • Mona Lisa Ultra` & `AI v2 Ultra`)**, gerçek bir yağlı boya ressamının tuvali katman katman inşa etme tekniğini GPU üzerinde matematiksel olarak uygular:

<p align="center">
  <img src="assets/monalisa-stages.png" alt="Mona Lisa Metodu — 5 Aşamalı Kalın'dan İnce'ye Boyama Süreci" width="100%"/>
</p>

### 📐 Mona Lisa Motoru Nasıl Çalışır? (5 Aşamalı Mimari)

```mermaid
flowchart LR
    A["1. Imprimatura<br/>(Geniş Alt Boya)<br/>~15-28px Spiral Astar"] --> B["2. Paint Transformer++<br/>Piramidi<br/>2x2 → 4x4 → 8x8 → 16x16 → 32x32"]
    B --> C["3. Edge-Tangent Flow<br/>Kavisli Bézier Akışı<br/>Renk Sınırında Durma"]
    C --> D["4. GPU Diferansiyellenebilir<br/>Cila + Monotonik Doğrulama<br/>Hata Düşmüyorsa Reddet"]
    D --> E["5. Mikro Detay &<br/>1px-2px Göz/Kenar<br/>Keskin Bitiriş"]
```

1. **Faz 0A — Imprimatura (Alt Boya / Zemin Astarı):**
   Görsel önce yumuşatılarak ~12–14 ana bölgesel tona ayrılır. Geniş fırçayla içe doğru kavisli spiraller çizilerek tuvalin tamamı kendi gerçek yerel rengiyle (ör. açık tenin altına asla siyah atmadan) boşluksuz kapatılır. Kenarlarda fırça yarıçapı kadar güvenli içe çekme (*inset*) uygulanır; böylece kalın fırça tuval çerçevesinden dışarı taşmaz.
2. **Faz 0B — Çok Ölçekli Paint Transformer++ Sinir Ağı Piramidi (`2×2 → 32×32`):**
   Eğer `models/artist_transformer.pt` yüklüyse, görüntü `2×2`, `4×4`, `8×8` (kaydırmalı ızgara), `16×16` (kaydırmalı ızgara) ve `32×32` ızgaralara bölünerek her hücre için **kuadratik kavisli Bézier fırça darbeleri** tahmin edilir. Her darbenin rengi doğrudan hedef görselin o eğri altındaki medyan piksellerinden alınarak renk kayması sıfırlanır.
3. **Yapı Tensörü (Structure-Tensor Edge-Tangent Flow) Takibi:**
   Görüntünün yerel gradyan akışı hesaplanır. Fırça darbeleri saç dalgalarını, dağ sırtlarını, çene hattını, göz kapaklarını ve kıvrımları takip ederek kıvrılır; keskin bir renk sınırına çarptığında otomatik olarak durarak küçük detayların bozulmasını engeller.
4. **Diferansiyellenebilir GPU Cila & Monotonik Hata Doğrulaması:**
   - **Mona Lisa Ultra (`ai_painter.py`)**: Kalın ve orta katmanlarda CUDA üzerinde izotropik piksel-uzayı diferansiyellenebilir Bézier optimizasyonu (Adam) uygular.
   - **AI v2 Ultra (`ai_painter_v2.py`)**: Yüz/göz algılama + spektral belirginlik (*saliency*) haritası ile tüm darbeleri şu birleşik hedef fonksiyonu kesin olarak artıracak şekilde doğrular:
     `J = 0.72 × Algısal Renk Benzerliği (CIELAB) + 0.28 × Yapı/Kenar Benzerliği (Sobel)`
   - Yerel hatayı kesin olarak azaltmayan **tek bir darbe bile** plana alınmaz!
5. **Mikro Detay & Göz / Dudak / Kontur Netleştirme:**
   En son aşamada fırça otomatik olarak en ince kademeye (2px / 1px) çekilir; göz bebekleri, kirpikler, ışık parıltıları ve ince keskin hatlar en üst katmana işlenir.

---

## ✨ Tüm Boyama Motorları

AutoPainter Studio, farklı oyunlara ve resim türlerine göre seçilebilen **6 farklı boyama motoru** içerir:

| Motor | Gereksinim | Temel Mantık & En İyi Olduğu Alan |
| :--- | :--- | :--- |
| **🏆 Galeri Pro — Süper Hibrit (%95)** | CPU / GPU (Opsiyonel) | **VTracer/LIVE** tarzı arkadan öne katmanlama + Öklid mesafe-dönüşümü eğrisel kontur soyma (`20px → 10px → 5px → 2.5px`), **Opaklık Glazing** (`%28–%76`), opsiyonel **Leke (Smudge)** ipek harmanlama ve **Lasso** blok dolgu. Sıfır yazıcı izi! |
| **🧠 AI Ressam (Mona Lisa / AI v2 Ultra)** | PyTorch (CUDA GPU önerilir) | **Imprimatura → Paint Transformer++ piramidi → Edge-Tangent Flow → GPU Bézier cilası**. Yağlı boya, portre ve manzaralarda en doğal ressam izlenimi. |
| **👑 Usta Ressam (İnsan Gibi)** | PyTorch (+ YOLOv8-Seg ops.) | **5 Fazlı İnsan Koreografisi:** `1. Kaba Eskiz → 2. Arka Plan → 3. Gövde & Saç → 4. Yüz & Göz (Portre Uzmanı) → 5. Işık Parıltıları`. 128×128 tür uzman modellerini destekler. |
| **🎨 Ressam Modu** | Sadece CPU | Hızlı, GPU gerektirmeyen içe doğru spiral dolgu + akıcı kontur birleştirme + opsiyonel 1px yüz/göz HD geçişi. |
| **⚡ Hızlı & Akıllı Mod** | Sadece CPU | Süreli yarışmalar (`Speed Draw` vb.) için 3–5 dakikalık düşük darbe sayılı (`~400–960` darbe), büyük fırçalı doğal çizim. |
| **✏️ Hızlı Eskiz & 🟦 Piksel Izgara** | Sadece CPU | 10–45 saniyede Manga / Karakalem / Anime eskiz çizimi veya `Starving Artists` için `32×32` piksel ızgara modu. |

### 🛠️ Ekstra Akıllı Özellikler
- **👻 Tıklama Geçirgen Hayalet Önizleme (Ghost Overlay):** Çizim sırasında hedef önizlemeyi tuvalin üstüne yarı saydam yansıtır; fare tıklamalarını tamamen oyuna geçirir.
- **🩺 Canlı Görsel Kontrol & Mevcut Tuvali Onar:** Çizim bittikten sonra (veya yarım kalan bir çizimde) ekrandaki gerçek tuvali yakalayıp hedef görselle piksel piksel karşılaştırır; resmi silmeden sadece eksik kalan renk ve detayları üstüne onarır!
- **🎯 Otomatik Fırça Çubuğu Ölçümü (LUT):** Oyundaki fırça kalınlığı kaydırıcısının doğrusal/logaritmik eğrisini canlı ekranda ölçerek her katmanda birebir doğru piksel çapını seçer.
- **💧 Gerçek Yarı Saydam Opaklık Glazing:** Roblox'un opaklık çubuğunu kullanarak `P* = clip(C_eski + (Hedef - C_eski) / α)` ters-alfa formülüyle ipeksi gökyüzü, bulut, su ve cilt geçişleri üretir.
- **🎮 Roblox Güvenli Win32 Giriş Motoru:** `SendInput` tabanlı DPI-duyarlı insan hızı kavisleri; `60 / 144 / 240 FPS` hız profilleriyle çizgi kopmasını ve nokta atlamasını önler.

---

## ⚙️ Kurulum

> **Gereksinimler:** Windows 10/11 ve Python **3.10 veya üzeri** (`tkinter` dahil — standart Python kurulumuyla birlikte gelir).

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/fatihtuncel-tr/auto-painter.git
cd auto-painter
```

### 2. Temel Paketleri Kurun (CPU Modları + Galeri Pro / Süper Hibrit)
```bash
pip install -r requirements.txt
```

### 3. (Opsiyonel) AI Ressam (Mona Lisa GPU) & Usta Ressam Paketleri
NVIDIA CUDA destekli ekran kartınız varsa, sisteminize uygun PyTorch CUDA sürümünü [pytorch.org](https://pytorch.org/get-started/locally/) üzerinden kurun (ör. CUDA 12.x):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install ultralytics
```
> **Not:** `PyTorch` kurulmasa bile **Galeri Pro (Süper Hibrit)**, **Ressam Modu**, **Hızlı Akıllı Mod**, **Eskiz** ve **Piksel Izgara** modlarının tamamı yüksek hızda çalışır.

### 4. Uygulamayı Başlatın
- **`baslat.bat`** dosyasına çift tıklayın **veya** terminalden çalıştırın:
```bash
python app.py
```

---

## 📖 Nasıl Kullanılır? (Adım Adım Rehber)

### Adım 1 — Görsel Yükle
- **`📂 Dosyadan Seç`** ile görsel açın veya herhangi bir resmi tarayıcıdan/ekrandan kopyalayıp uygulamada **`Ctrl+V`** ile anında yapıştırın.
- Gerekirse `↺ Sola 90°`, `↻ Sağa 90°`, `⇄ Aynala` ve **`Tuvale Uydur`** seçenekleriyle kadrajı ayarlayın.
- **`✨ En İyi Ayarı Otomatik Bul`** butonuna basarak görselin türüne göre en yüksek benzerliği veren ayarları tek tıkla bulabilirsiniz.

### Adım 2 — Tuval Alanını Seç
- **`🎯 Ekrandan Tuval Alanı Seç`** butonuna basın. Pencere gizlenir ve ekran dondurulur.
- Roblox veya MS Paint tuvalinin sol üst köşesinden sağ alt köşesine sürükleyip bırakın.

### Adım 3 — Renk Seçim Modunu Kalibre Et
Kullandığınız oyunun arayüzüne göre 5 moddan birini seçin:
- **🔢 Otomatik `#HEX` (Roblox & Win11 Paint için en kaliteli):**
  1. `1. Pencere Aç` → Oyundaki renk seçiciyi açan buton
  2. `2. HEX Kutusu*` → `#RRGGBB` kodunun yazıldığı metin kutusu
  3. `3. Onay / Kapat` → `Tamam` veya pencereyi kapatan `X` butonu
  4. **`🧪 Test (Kırmızı)`** butonuna basıp doğrulayın!
- **🎡 Renk Tekerleği (Roblox Wheel):** Önce renk çemberini, sonra parlaklık çubuğunu seçip `🧪 Test Et` ile doğrulayın.
- **🎨 Otomatik Palet:** Sabit renk kutuları olan oyunlarda (MS Paint 20'li palet, Skribbl.io vb.) `Izgara Tara` veya `Tek Tek Renk Tıkla` ile renkleri bir kez tanıtın.
- **🧩 Renkli Katmanlar:** Yarı otomatik mod; her renkten önce duraklar, `#HEX` kodunu panoya kopyalar, siz rengi seçip **`F9`** tuşuna basınca o katmanı çizer.
- **✏️ Hızlı Çizgi / Eskiz:** Tek renk siyah-beyaz çizim (Manga, Ultra Portre Taramalı, Karakalem, Kenar, Anime).

### Adım 4 — Fırça, Opaklık & Araç Kalibrasyonu (Önerilen)
Kalın → ince geçişler (`Mona Lisa`, `Galeri Pro`, `Usta Ressam`) için:
1. **`🖌️ Çubuk Seç`** ile oyundaki fırça boyutu kaydırıcısını seçin ve **`🎯 Otomatik Ölç`** ile kalınlık tablosunu (LUT) çıkarın.
2. *(Galeri Pro / Süper Hibrit için opsiyonel)* **`💧 Opaklık Çubuğu`**, **`👆 Leke`**, **`🪄 Lasso`** ve **`🖌️ Fırça`** butonlarının yerlerini gösterin.

### Adım 5 — Profili Kaydet & Çizimi Başlat!
- **5. Kalibrasyon Profilleri** bölümünden ayarlarınızı kaydedin (ör. `Roblox DMPgram`, `MS Paint`). Bir dahaki sefere tek tıkla yükleyebilirsiniz!
- **Hız Profili** olarak Roblox'ta ekran tazeleme hızınıza göre **`Roblox 60 / 144 / 240 FPS`** seçin.
- **`▶ ÇİZİMİ BAŞLAT`** butonuna basın; 3 saniyelik geri sayımdan sonra oyun penceresini önde bırakın ve izleyin!

---

## ⌨️ Kısayollar (Oyun İçindeyken de Çalışır)

| Kısayol | İşlev |
| :---: | :--- |
| **`ESC`** | Çizimi **anında durdurur** ve fare tuşunu güvenle bırakır. |
| **`F8`** | Çizimi **duraklatır / devam ettirir**. |
| **`F9`** | Renkli Katmanlar modunda sonraki renk katmanına geçer. |
| **`Ctrl + V`** | Panodaki görseli anında uygulamaya yapıştırır. |

---

## 🧪 Kendi AI Modellerini Eğit (Ücretsiz Google Colab)

Repo boyutu temiz ve hızlı tutulduğu için büyük `.pt` ağırlık dosyaları git geçmişine eklenmemiştir. İsterseniz doğrudan projedeki hazır Google Colab notebook'larıyla kendi modellerinizi ücretsiz GPU üzerinde eğitip `models/` klasörüne koyabilirsiniz:

| Notebook | Çıktı Dosyası | Açıklama |
| :--- | :--- | :--- |
| [`train_artist_transformer_colab.ipynb`](train_artist_transformer_colab.ipynb) | `models/artist_transformer.pt` | **64×64 Paint Transformer++** — Mona Lisa & AI v2 Ultra motorları için kavisli Bézier darbe sinir ağı. |
| [`train_master_artist_colab.ipynb`](train_master_artist_colab.ipynb) | `models/master_portrait.pt`<br/>`models/master_landscape.pt`<br/>`models/master_anime.pt` | **128×128 Akış-Duyarlı Uzman Modeller** — `👑 Usta Ressam` modu için Portre, Manzara ve Anime uzmanları. |

> **Bilgi:** `.pt` dosyaları olmadan da **Mona Lisa GPU Bézier Motoru** ve **Galeri Pro (Süper Hibrit)** tam performansla çalışır; ağırlıkları eklediğinizde otomatik olarak algılanıp hibrit sinir ağı hızlandırması devreye girer.

---

## 🗂️ Proje Yapısı

```text
auto-painter/
├── app.py                                 # Ana Tkinter masaüstü arayüzü, canlı HUD & iş akışı
├── ai_painter.py                          # 🧠 AI Ressam (Mona Lisa Ultra • Paint Transformer++ & GPU Bézier)
├── ai_painter_v2.py                       # ✨ AI v2 Ultra (CIELAB+Sobel koordinat çıkışı & yüz odağı)
├── master_artist.py                       # 👑 Usta Ressam (5 fazlı insan koreografisi & 128×128 uzmanlar)
├── gallery_painter.py                     # ✨ Galeri Pro (Opaklık glazing, Zelda cel-shading, Catmull-Rom)
├── hybrid_master.py                       # 🏆 Süper Hibrit (%95 • Sıfır yazıcı, Smudge, Lasso & canlı onarım)
├── artist_engine.py                       # 🎨 CPU Ressam Modu & ⚡ Hızlı Akıllı Mod (spiral & akış darbeleri)
├── image_processor.py                     # Palet çıkarma (K-Means/CIELAB), vektörleştirme & benzerlik ölçümü
├── win_input.py                           # Win32 SendInput fare/klavye motoru & Roblox güvenli sürükleme
├── overlays.py                            # Tam ekran bölge/nokta seçici & tıklama geçirgen Hayalet Önizleme
├── profiles.py                            # Oyun/monitör bazlı kalibrasyon profili kaydetme & yükleme
├── baslat.bat                             # Tek tıkla Windows başlatıcı
├── requirements.txt                       # Python bağımlılıkları
├── train_artist_transformer_colab.ipynb   # Paint Transformer++ (64×64) Google Colab eğitim defteri
├── train_master_artist_colab.ipynb        # Usta Ressam Uzmanları (128×128) Google Colab eğitim defteri
├── models/                                # Eğitilmiş .pt ağırlıklarının konacağı klasör
├── profiles/                              # Kullanıcının yerel kalibrasyon profilleri (.json)
└── assets/                                # Showcase & aşama aşama boyama görselleri
```

---

## ⚠️ Sorumluluk Reddi & Lisans

Bu proje **eğitim, bilgisayarlı görü / algoritmik boyama araştırmaları ve kişisel eğlence** amaçlı geliştirilmiştir. Çevrimiçi oyunlarda kullanırken ilgili platformun ve oyun sunucusunun kurallarına dikkat ediniz.

Bu proje [MIT Lisansı](LICENSE) altında açık kaynak olarak sunulmaktadır.
