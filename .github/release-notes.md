<!-- Published as the body of every GitHub Release (see workflows/release.yml). Update before tagging a new version. -->
## What's new in v1.1.0

- 🌍 **English interface** — new language selector (English / Türkçe) in the top-right corner of the app
- 📦 **Portable Windows build** — no Python needed: download the zip, extract it, run it
- 🛠️ **Fix:** the app now starts on installs without PyTorch (CPU-only installs crashed at launch before)
- 🤖 **CI:** every push is built automatically; version tags publish the zip

## Download & run (Windows 10/11)

1. Download **AutoPainterStudio-Windows.zip** below and extract it to a normal folder such as your Desktop.
2. Double-click **AutoPainterStudio.exe**. No Python needed.

Good to know:

- The interface starts in Turkish — choose **English** in the language selector at the top-right corner.
- The portable build includes the CPU engines: Gallery Pro (Super Hybrid), Artist Mode, Fast & Smart, Sketch and Pixel Grid. The GPU engines (Mona Lisa Ultra, AI v2, Master Artist) need PyTorch and the pre-trained models from [v1.0.0](https://github.com/fatihtuncel-tr/auto-painter/releases/tag/v1.0.0) — run from source as described in the README.
- Windows SmartScreen may warn because the app is not code-signed. Click **More info → Run anyway**.

### 🇹🇷 Türkçe

1. **AutoPainterStudio-Windows.zip** dosyasını indirip masaüstü gibi normal bir klasöre çıkarın.
2. İçindeki **AutoPainterStudio.exe** dosyasına çift tıklayın. Python gerekmez.

Arayüz Türkçe açılır. Taşınabilir sürüm CPU motorlarını içerir; GPU motorları için README'deki kaynaktan kurulumu kullanın. Windows SmartScreen uyarı verirse **Ek bilgi → Yine de çalıştır** deyin.

---
