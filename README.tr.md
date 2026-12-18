<div align="center">

# 🎨 AutoPainter Studio

**Roblox çizim oyunları ve MS Paint için otomatik ressam — herhangi bir resmi, insan eli gibi kavisli fırça darbeleriyle otomatik olarak tabloya çevirir.**

[![English](https://img.shields.io/badge/Language-English-0284c7?style=for-the-badge)](README.md)
[![Türkçe](https://img.shields.io/badge/T%C3%BCrk%C3%A7e-Rehber-e11d48?style=for-the-badge)](README.tr.md)

[![GitHub Stars](https://img.shields.io/github/stars/fatihtuncel-tr/auto-painter?style=flat-square&logo=github&color=f59e0b)](https://github.com/fatihtuncel-tr/auto-painter/stargazers)
[![Download](https://img.shields.io/github/v/release/fatihtuncel-tr/auto-painter?style=flat-square&color=10b981&label=%C4%B0ndir)](https://github.com/fatihtuncel-tr/auto-painter/releases/latest)
[![Build](https://github.com/fatihtuncel-tr/auto-painter/actions/workflows/build.yml/badge.svg)](https://github.com/fatihtuncel-tr/auto-painter/actions/workflows/build.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Windows-10%20%2F%2011-0078d6?style=flat-square&logo=windows&logoColor=white)
![PyTorch CUDA](https://img.shields.io/badge/AI-PyTorch%20%2F%20CUDA-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)

*Yazıcı gibi satır satır tarayan robotik botların aksine; geniş alt boyadan ince detaya, gerçek bir ressam gibi katman katman boyar.*

<br/>

<img src="assets/monalisa-timelapse.gif" alt="AutoPainter Studio Mona Lisa GPU Kalın'dan İnce'ye Hızlandırılmış Boyama" width="540"/>

<sub><i><b>Mona Lisa Ultra</b> GPU motorunun gerçek çıktısı — boş beyaz tuvalden son dokunuşa kadar sıfır yatay yazıcı taramasıyla kavisli boyama.</i></sub>

</div>

---

## ✨ Bir Bakışta

- 🏆 **Roblox DMPgram haftalık liderlik tablosunda 1.** — kanıtı aşağıda
- 🎮 **Roblox** (Free Draw, DMPgram, Speed Draw, Starving Artists, Draw & Donate), **MS Paint**, **Skribbl.io** ve **Gartic Phone** içinde çalışır
- 📦 **Tek tıkla taşınabilir uygulama** — Python gerekmez ([Windows için indir](https://github.com/fatihtuncel-tr/auto-painter/releases/latest/download/AutoPainterStudio-Windows.zip))
- 🖥️ **GPU şart değil** — CPU motorları zaten tam renkli resim çizer; NVIDIA ekran kartı yapay zeka motorlarını açar
- 🌍 **Türkçe ve İngilizce arayüz** — Windows dilinizle açılır, sağ üst köşeden istediğiniz an değiştirin
- 🆓 Ücretsiz ve açık kaynak ([MIT](LICENSE))

**Kaputun altında:** klasik botlar görseli yazıcı gibi satır satır tarar. AutoPainter Studio ise önce geniş **Imprimatura** alt boyayı atar; ardından kavisli **Paint Transformer++** Bézier darbeleri, yarı saydam **Opaklık Glazing** geçişleri ve keskin mikro detaylarla — **Roblox Free Draw, DMPgram, Speed Draw, Starving Artists, Draw & Donate, MS Paint, Skribbl.io ve Gartic Phone** içinde — gerçek bir ressam gibi boyar.

## 🚀 2 Dakikada Dene

### Seçenek A — Taşınabilir uygulama (Python gerekmez)

1. [**AutoPainterStudio-Windows.zip**](https://github.com/fatihtuncel-tr/auto-painter/releases/latest/download/AutoPainterStudio-Windows.zip) dosyasını indirin (yaklaşık 80 MB) ve masaüstü gibi normal bir klasöre çıkarın.
2. **`AutoPainterStudio.exe`** dosyasına çift tıklayın.

> Uygulama imzalı olmadığı için Windows SmartScreen uyarı verebilir — **Ek bilgi → Yine de çalıştır** deyin. Taşınabilir sürüm CPU motorlarını içerir. Kendi içinde paketli bağımsız bir uygulama olduğu için **bilgisayarınıza kendiniz kurduğunuz PyTorch'u kullanamaz** — GPU motorları için Seçenek B veya C'yi kullanın.

### Seçenek B — ⚡ Hızlı Kurulum (GPU dahil tüm motorlar) — Windows

1. Bu projeyi **Code → Download ZIP** (yukarıdaki yeşil düğme) ile indirin ve **klasöre çıkarın** — sağ tık → *Tümünü ayıkla*; ZIP'in içinden çalıştırmayın. `C:\AutoPainter` gibi sade bir klasör en iyisidir (OneDrive olmasın).
2. **`quick_install.bat`** dosyasına çift tıklayın.

Python'u bulur (yoksa kurmayı önerir), özel bir ortam hazırlar, ekran kartınıza uygun PyTorch'u seçer (**NVIDIA varsa CUDA sürümü, yaklaşık 3 GB; NVIDIA yoksa küçük CPU sürümü**), hazır AI modellerini indirir ve masaüstüne **AutoPainter Studio** kısayolu koyar. Çoğu indirme olmak üzere 5–15 dakika sürer. Onarmak veya güncellemek için istediğiniz zaman yeniden çalıştırabilirsiniz.

### Seçenek C — Kaynaktan çalıştır (geliştiriciler)

> **Gereksinimler:** Windows 10/11 ve [Python 3.10+](https://www.python.org/downloads/) (kurulumda **Add python.exe to PATH** kutusunu işaretleyin).

```bash
git clone https://github.com/fatihtuncel-tr/auto-painter.git
cd auto-painter
pip install -r requirements.txt
python app.py
```

Git yok mu? Bu sayfada **Code → Download ZIP** ile indirip klasöre çıkarın, o klasörde bir terminal açıp son iki komutu çalıştırın. Sonra aşağıdaki "Adım Adım Nasıl Kullanılır?" bölümünü izleyin. İsteğe bağlı GPU motorları ve hazır modeller için kurulum bölümüne bakın.

---

## 🏆 Roblox Çizim Yarışmasında 1.'lik Başarısı & Gerçek Çıktılar

**AutoPainter Studio**, insan eliyle boyanmış hissiyatı veren çok katmanlı kavisli fırça motoruyla **Roblox DMPgram haftalık liderlik tablosunda 1. sıraya** yerleşmiştir:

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

## 🎮 Desteklenen Oyunlar ve Çizim Uygulamaları

| Oyun / Uygulama | En İyi Renk Modu | Önerilen Motor | Hız Profili |
| :--- | :--- | :--- | :--- |
| **Roblox — Free Draw / DMPgram / Draw Me** | `#HEX` veya `Renk Tekerleği` | 🏆 **Süper Hibrit (%95)** veya 🧠 **Mona Lisa Ultra** | `Roblox 144 / 240 FPS` |
| **Roblox — Speed Draw / Süreli Yarışmalar** | `Otomatik Palet` / `Tekerlek` | ⚡ **Hızlı & Akıllı Mod** (≤3–5 dk) | `Roblox 144 FPS` |
| **Roblox — Starving Artists / Piksel Sanat** | `Otomatik Palet` / `#HEX` | 🟦 **Piksel Izgara (`32×32`)** | `Roblox 60 / 144 FPS` |
| **Roblox — Draw & Donate / Spray Paint** | `#HEX` veya `Renk Tekerleği` | 🧠 **AI v2 Ultra** veya 👑 **Usta Ressam** | `Roblox 60 / 144 FPS` |
| **Windows 10 / 11 MS Paint** | `#HEX` veya `Otomatik Palet` | 🏆 **Süper Hibrit** veya 🧠 **Mona Lisa Ultra** | `Turbo` / `Hızlı` |
| **Skribbl.io / Gartic Phone / Tarayıcı** | `Otomatik Palet` | ✏️ **Hızlı Eskiz** veya 🎨 **Ressam Modu** | `Hızlı` / `Normal` |

---

## 🧠 Aşama Aşama Boyama Mantığı & "Mona Lisa Metodu"

Klasik otomatik çizim botları görseli bir yazıcı gibi soldan sağa düz çizgilerle tarar; bu hem yapay görünür hem de çapraz kenarlarda tırtıklı basamaklar ve beyaz boşluklar bırakır.

**AutoPainter Studio**'nun **Mona Lisa Metodu (`AI Ressam • Mona Lisa Ultra` & `AI v2 Ultra`)**, klasik bir yağlı boya ressamının tuvali katman katman inşa etme tekniğini GPU üzerinde matematiksel olarak uygular:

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
   Görsel yumuşatılarak ~12–14 ana bölgesel tona ayrılır. Geniş fırçayla içe doğru kavisli spiraller çizilerek tuvalin tamamı kendi yerel rengiyle (ör. açık tenin altına asla koyu boya atmadan) sıfır boşlukla kapatılır. Kenarlarda fırça yarıçapı kadar güvenli içe çekme (*inset*) uygulanır.
2. **Faz 0B — Çok Ölçekli Paint Transformer++ Sinir Ağı Piramidi (`2×2 → 32×32`):**
   Hazır `models/artist_transformer.pt` modeliyle görüntü `2×2`, `4×4`, kaydırmalı `8×8`, kaydırmalı `16×16` ve `32×32` ızgaralara bölünerek her hücre için **kuadratik kavisli Bézier fırça darbeleri** üretilir. Her darbenin rengi doğrudan o eğri altındaki medyan hedef piksellerden alınır (sıfır renk kayması).
3. **Yapı Tensörü (Edge-Tangent Flow) Takibi:**
   Fırça darbeleri saç dalgalarını, dağ sırtlarını, çene hattını, göz kapaklarını ve kıvrımları takip ederek kıvrılır; keskin renk sınırlarına geldiğinde otomatik olarak durup küçük detayları korur.
4. **Diferansiyellenebilir GPU Cila & Monotonik Hata Doğrulaması:**
   - **Mona Lisa Ultra (`ai_painter.py`)**: Kalın ve orta katmanlarda CUDA üzerinde diferansiyellenebilir Bézier optimizasyonu (Adam) uygular.
   - **AI v2 Ultra (`ai_painter_v2.py`)**: Yüz/göz algılama + spektral belirginlik (*saliency*) haritası ile tüm darbeleri şu hedef fonksiyonu kesin olarak artıracak şekilde doğrular:
     `J = 0.72 × Algısal Renk Benzerliği (CIELAB) + 0.28 × Yapı/Kenar Benzerliği (Sobel)`
   - Yerel hatayı kesin olarak azaltmayan **tek bir darbe bile** plana alınmaz!
5. **Mikro Detay & Göz / Dudak / Kontur Netleştirme:**
   En son aşamada fırça en ince kademeye (`2px / 1px`) çekilir; göz bebekleri, kirpikler, ışık parıltıları ve ince keskin hatlar en üst katmana işlenir.

---

## ✨ Tüm 6 Boyama Motoru & Akıllı Özellikler

| Motor | Gereksinim | Öne Çıkan Özellikler |
| :--- | :--- | :--- |
| **🏆 Galeri Pro — Süper Hibrit (%95)** | CPU / Opsiyonel GPU | **VTracer/LIVE** arkadan öne katmanlama + Öklid mesafe-dönüşümü eğrisel kontur soyma (`20px → 10px → 5px → 2.5px`), **Opaklık Glazing** (`%28–%76`), opsiyonel **Leke (Smudge)** ipek harmanlama ve **Lasso** blok dolgu. |
| **🧠 AI Ressam (Mona Lisa / AI v2 Ultra)** | PyTorch (CUDA GPU önerilir) | **Imprimatura → Paint Transformer++ → Edge-Tangent Flow → GPU Bézier cilası**. Portre ve manzaralarda en gerçekçi ressam görünümü. |
| **👑 Usta Ressam (İnsan Gibi)** | PyTorch (+ YOLOv8-Seg) | **5 Fazlı İnsan Koreografisi:** `1. Eskiz → 2. Arka Plan → 3. Gövde/Saç → 4. Yüz/Göz (Portre Uzmanı) → 5. Işık Parıltıları`. 128×128 tür uzman modellerini destekler. |
| **🎨 Ressam Modu** | Sadece CPU | GPU gerektirmeyen içe doğru spiral dolgu + akıcı kontur birleştirme + opsiyonel 1px yüz/göz HD geçişi. |
| **⚡ Hızlı & Akıllı Mod** | Sadece CPU | Süreli yarışmalar için 3–5 dakikalık düşük darbe sayılı (`~400–960` darbe), büyük fırçalı doğal çizim. |
| **✏️ Hızlı Eskiz & 🟦 Piksel Izgara** | Sadece CPU | 10–45 saniyede Manga / Karakalem / Anime eskiz veya `Starving Artists` için `32×32` piksel ızgara. |

### 🛠️ Profesyonel Yardımcı Araçlar
- **👻 Tıklama Geçirgen Hayalet Önizleme:** Çizim sırasında hedef önizlemeyi tuval üstüne yarı saydam yansıtır; fare tıklamalarını oyuna geçirir.
- **🩺 Canlı Görsel Kontrol & Mevcut Tuvali Onar:** Ekrandaki mevcut çizimi hedef görselle piksel piksel karşılaştırıp resmi silmeden sadece eksik renk ve detayları üstüne tamamlar!
- **🎯 Otomatik Fırça Çubuğu Ölçümü (LUT):** Oyundaki fırça kalınlığı kaydırıcısını canlı ölçerek her katmanda birebir doğru piksel çapını seçer.
- **💧 Gerçek Yarı Saydam Opaklık Glazing:** `P* = clip(C_eski + (Hedef - C_eski) / α)` ters-alfa formülüyle ipeksi gökyüzü, bulut, su ve cilt geçişleri üretir.
- **🎮 Roblox Güvenli Win32 Giriş Motoru:** `60 / 144 / 240 FPS` hız profilleriyle çizgi kopmasını ve nokta atlamasını önler.

---

## ⚙️ Kurulum & Tek Tıkla Hazır AI Modelleri

> **Gereksinimler:** Windows 10/11 ve **Python 3.10+** (`tkinter` standart kurulumla birlikte gelir).

### 1. Depoyu Klonlayın & Temel Paketleri Kurun
```bash
git clone https://github.com/fatihtuncel-tr/auto-painter.git
cd auto-painter
pip install -r requirements.txt
```

### 2. (Opsiyonel) AI GPU Motorlarını Aktifleştirin (Mona Lisa & Usta Ressam)
**Windows'ta en kolayı:** **`quick_install.bat`** dosyasına çift tıklayın (*2 Dakikada Dene → Seçenek B*). Ekran kartınıza uygun PyTorch'u seçer, 3. adımı da sizin yerinize yapar.

**Elle kurulum:** PyTorch'u **ve** TorchVision'ı aynı adresten, ardından Ultralytics'i — bu sırayla — kurun:
```bash
# NVIDIA RTX 20 / 30 / 40 / 50 (güncel sürücü):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# NVIDIA kartınız yoksa bunun yerine  https://download.pytorch.org/whl/cpu  kullanın
pip install ultralytics
```
> ⚠️ Windows'ta düz `pip install torch` **yalnızca CPU** sürümünü kurar; Ultralytics'i önce kurmak da CUDA sürümünü CPU sürümüyle değiştirebilir. GTX 10 serisi ve daha eski kartlar için `cu128` yerine `cu126` kullanın.
> *GPU'nuz yoksa da **Galeri Pro (Süper Hibrit %95)**, **Ressam Modu**, **Hızlı Akıllı Mod**, **Eskiz** ve **Piksel Izgara** tamamen CPU ile sorunsuz çalışır.*

### 3. Hazır Eğitilmiş AI Modellerini Tek Tıkla İndirin (`v1.0.0` Release)
Saatlerce eğitim beklemeden resmi [**GitHub Release `v1.0.0`**](https://github.com/fatihtuncel-tr/auto-painter/releases/tag/v1.0.0) üzerindeki SHA-256 doğrulamalı hazır modelleri tek komutla `models/` klasörüne indirebilirsiniz:

```bash
# Tüm 3 hazır modeli (~128 MB) otomatik indir & doğrula:
python download_models.py

# Sadece Mona Lisa & AI v2 için Paint Transformer++ indir (19.4 MB):
python download_models.py --monalisa
```
*(Windows'ta doğrudan **`modelleri_indir.bat`** dosyasına çift tıklamanız da yeterli!)*

| Model Dosyası | Boyut | Görevi |
| :--- | :---: | :--- |
| `models/artist_transformer.pt` | `19.4 MB` | **64×64 Paint Transformer++** — `Mona Lisa Ultra` & `AI v2 Ultra` motoru |
| `models/master_portrait.pt` | `57.6 MB` | **128×128 Portre Uzmanı** — Yüz, göz, saç & klasik portreler (`Usta Ressam`) |
| `models/master_anime.pt` | `57.6 MB` | **128×128 Anime Uzmanı** — Anime, cel-shading & illüstrasyonlar (`Usta Ressam`) |

### 4. Uygulamayı Başlatın
**`baslat.bat`** dosyasına çift tıklayın veya terminalden çalıştırın:
```bash
python app.py
```

---

## 📖 Adım Adım Nasıl Kullanılır?

> *Sağ üstteki dil listesinden **Türkçe** ile **English** arasında geçiş yapabilirsiniz (seçiminiz hatırlanır). Aşağıdaki buton adları Türkçe arayüze göredir.*

1. **Görsel Yükle:** `📂 Dosyadan Seç` ile dosya açın veya herhangi bir resmi kopyalayıp uygulamada **`Ctrl+V`** ile yapıştırın. Tek tıkla en iyi ayar için **`✨ En İyi Ayarı Otomatik Bul`** butonunu kullanabilirsiniz.
2. **Tuval Alanı Seç:** `🎯 Ekrandan Tuval Alanı Seç` butonuna tıklayıp Roblox veya MS Paint tuvalinin köşesinden köşesine sürükleyin.
3. **Renk Modunu Kalibre Et:**
   - **🔢 Otomatik `#HEX` (Roblox & Win11 Paint için en iyi):** `1. Pencere Aç` → `2. HEX Kutusu*` → `3. Onay / Kapat (X)` noktalarını seçip **`🧪 Test (Kırmızı)`** ile doğrulayın.
   - **🎡 Renk Tekerleği:** Renk çemberi + parlaklık çubuğunu seçip test edin.
   - **🎨 Otomatik Palet:** Sabit renk kutularını `Izgara Tara` veya `Tek Tek Renk Tıkla` ile tanıtın.
   - **🧩 Renkli Katmanlar:** Her renk öncesi duraklar, `#HEX` kodunu kopyalar; rengi seçip **`F9`** tuşuna basınca o katmanı çizer.
4. **Fırça & Araç Kalibrasyonu:** **`🖌️ Çubuk Seç`** + **`🎯 Otomatik Ölç`** ile fırça çubuğunu tanıtın. *(Galeri Pro için opsiyonel: Opaklık, Leke, Lasso, Fırça butonları.)*
5. **Profili Kaydet & Başlat:** **5. Kalibrasyon Profilleri** bölümünden kaydedin, Roblox'ta **`Roblox 60 / 144 / 240 FPS`** hız profilini seçip **`▶ ÇİZİMİ BAŞLAT`** butonuna basın!

---

## ⌨️ Kısayollar (Oyun İçinde Global Çalışır)

| Kısayol | İşlev |
| :---: | :--- |
| **`ESC`** | Çizimi **anında durdurur** ve fare tuşunu güvenle bırakır. |
| **`F8`** | Çizimi **duraklatır / devam ettirir**. |
| **`F9`** | Renkli Katmanlar modunda sonraki renk katmanına geçer. |
| **`Ctrl + V`** | Panodaki görseli anında uygulamaya yapıştırır. |

---

## 🧪 Kendi Modellerini Eğit (Ücretsiz Google Colab)

Kendi veri setinizle eğitim yapmak veya `master_landscape.pt` eğitmek için projedeki Colab notebook'larını kullanabilirsiniz:
- [`train_artist_transformer_colab.ipynb`](train_artist_transformer_colab.ipynb) — 64×64 Paint Transformer++
- [`train_master_artist_colab.ipynb`](train_master_artist_colab.ipynb) — 128×128 Portre / Manzara / Anime Uzmanları

---

## ⭐ Destek & Lisans

Proje hoşunuza gittiyse veya Roblox yarışmalarında işinize yaradıysa sağ üstten **⭐ Star** vererek destek olabilirsiniz!

> **Sorumluluk Reddi:** Bu proje eğitim, bilgisayarlı görü / algoritmik boyama araştırmaları ve kişisel eğlence amaçlıdır. Çevrimiçi oyunlarda kullanırken platform ve sunucu kurallarına dikkat ediniz.

[MIT Lisansı](LICENSE) altında açık kaynak olarak sunulmaktadır.
