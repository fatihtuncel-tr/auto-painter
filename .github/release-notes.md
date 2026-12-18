<!-- Published as the body of every GitHub Release (see workflows/release.yml). Update before tagging a new version. -->
## What's new in v1.1.2

- ⚡ **Quick Install for the GPU engines (Windows)** — get the source (**Source code (zip)** below, or *Code → Download ZIP*), extract it and double-click **`quick_install.bat`**. It finds or installs Python, builds a private environment, picks the right PyTorch for your graphics card (NVIDIA → CUDA build, otherwise the small CPU build), downloads the pre-trained AI models and adds an **AutoPainter Studio** shortcut to your desktop.
- 💬 **Clearer message in the portable app** — it used to say "pip install torch", which cannot help: the portable app is self-contained and cannot use a PyTorch you installed yourself. It now says so and, when you try a GPU engine, offers the install guide.
- 📖 **Corrected PyTorch commands in the README** — CUDA 12.8 build (also covers RTX 50-series cards), TorchVision from the same index, and the right install order.
- 🧪 Unit tests now run on every push.

## Download & run (Windows 10/11)

**Portable app — CPU engines, no Python needed**

1. Download **AutoPainterStudio-Windows.zip** below and **extract it** to a normal folder such as your Desktop (don't run it from inside the zip).
2. Double-click **AutoPainterStudio.exe**.

**All engines incl. GPU (Mona Lisa Ultra, AI v2, Master Artist) — Quick Install**

1. Download **Source code (zip)** below and extract it to a simple folder such as `C:\AutoPainter` (not inside OneDrive).
2. Double-click **`quick_install.bat`** and follow the prompts — about 5–15 minutes, roughly 3 GB of downloads on an NVIDIA card.

Good to know:

- The interface starts in your Windows language (Turkish on Turkish Windows, English elsewhere); change it in the language selector at the top-right corner.
- The portable build includes the CPU engines: Gallery Pro (Super Hybrid), Artist Mode, Fast & Smart, Sketch and Pixel Grid. The GPU engines need PyTorch and the pre-trained models from [v1.0.0](https://github.com/fatihtuncel-tr/auto-painter/releases/tag/v1.0.0) — Quick Install sets up both.
- Windows SmartScreen may warn because the app is not code-signed. Click **More info → Run anyway**.

### 🇹🇷 Türkçe

**Taşınabilir uygulama (CPU motorları, Python gerekmez):** **AutoPainterStudio-Windows.zip** dosyasını indirip masaüstü gibi normal bir klasöre **çıkarın** (zip'in içinden çalıştırmayın), sonra **AutoPainterStudio.exe** dosyasına çift tıklayın.

**GPU dahil tüm motorlar (Hızlı Kurulum):** **Source code (zip)** dosyasını indirip `C:\AutoPainter` gibi sade bir klasöre çıkarın (OneDrive olmasın), **`quick_install.bat`** dosyasına çift tıklayın ve ekrandaki adımları izleyin. Yaklaşık 5–15 dakika sürer; NVIDIA kartta yaklaşık 3 GB indirir. Python'u bulur (yoksa kurmayı önerir), ekran kartınıza uygun PyTorch'u seçer, hazır modelleri indirir ve masaüstüne kısayol koyar.

Taşınabilir uygulama kendi içinde paketli olduğu için bilgisayarınıza kendiniz kurduğunuz PyTorch'u kullanamaz; GPU motorları için Hızlı Kurulum'u kullanın. Arayüz Windows'un diliyle açılır; sağ üstteki dil listesinden değiştirebilirsiniz. Windows SmartScreen uyarı verirse **Ek bilgi → Yine de çalıştır** deyin.

---
