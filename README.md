# Video üretim hattı

Her video `videos/<ad>/script.json` dosyasından üretilir (metin + her bölümün görseli).

```bash
pip install edge-tts numpy pillow
python tools/tts.py videos/01-tevbe-besmele     # Microsoft Türkçe ses (tr-TR-AhmetNeural)
python tools/render.py videos/01-tevbe-besmele  # video.mp4 + thumbnail.jpg
```

Görsel türleri: `title`, `keyword`, `quote`, `besmele`, `number`, `end`.
Fontlar (`assets/fonts`) SIL Open Font License ile dağıtılan Montserrat, Cinzel ve Amiri'dir.
