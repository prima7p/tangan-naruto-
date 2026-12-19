# Tangan Naruto — Rasengan Hand Tracking VFX

> *"You learnt to code just so you could do something like this — Dattebayo!"*

Efek visual **Rasengan** *real-time* di webcam menggunakan **Python**, **OpenCV**, dan **MediaPipe HandLandmarker**. Buka telapak tanganmu menghadap kamera untuk mengumpulkan Chakra dan memunculkan pusaran angin Rasengan, lalu kepalkan atau balikkan tangan untuk menghilangkannya seketika.

![Tekstur Rasengan VFX](rasengan_vfx.png)

---

## Fitur Utama

- **Deteksi 21 Titik Tangan (MediaPipe Tasks)**: melacak posisi dan ukuran telapak tangan secara *real-time* sehingga ukuran bola Rasengan otomatis menyesuaikan jarak tangan ke kamera.
- **Deteksi Arah Telapak vs Punggung Tangan**: menggunakan *2D cross product* vektor telapak dan *handedness* sehingga Rasengan **hanya** muncul di sisi **telapak tangan** terbuka, bukan di punggung tangan.
- **Animasi VFX Pusaran Angin Berlapis**:
  - Dua lapis pusaran angin luar yang berputar berlawanan arah dan berdenyut dinamis.
  - Inti bola Chakra berkecepatan tinggi dengan anyaman serat elips 3D hidup dan denyut cahaya putih-sian.
  - *Premultiplied Alpha Glow* agar latar hitam 100% transparan dan pendaran biru tetap tajam di ruangan terang maupun gelap.
- **Tampilan Kamera Bersih**: tanpa kotak HUD atau teks pengganggu di layar, cocok untuk rekaman video/kamera langsung.

---

## Persyaratan

- Python 3.9+
- Webcam aktif
- Pustaka Python:
  - `opencv-python`
  - `mediapipe`
  - `numpy`

Instal dependensi dengan `pip`:

```bash
pip install opencv-python mediapipe numpy
```

---

## Cara Menjalankan

1. Clone repositori ini:
   ```bash
   git clone https://github.com/prima7p/tangan-naruto-.git
   cd tangan-naruto-
   ```
2. Jalankan skrip utama:
   ```bash
   python rasengan.py
   ```
   *(File model `hand_landmarker.task` sudah disertakan, dan akan diunduh otomatis jika belum ada.)*
3. **Kontrol**:
   - **Buka telapak tangan menghadap kamera**: bola Rasengan muncul dan membesar di telapak tangan.
   - **Kepalkan tangan / balikkan ke punggung tangan**: Rasengan langsung menghilang.
   - **Tekan `Q` atau `ESC`**: keluar dari aplikasi.

---

## Kustomisasi Jutsu

Beberapa konstanta di bagian atas `rasengan.py` bisa langsung diubah sesuai selera:

| Konstanta | Default | Fungsi |
| :--- | :--- | :--- |
| `KECEPATAN_CHAKRA` | `0.03` | Kecepatan membesarnya bola Rasengan saat telapak tangan dibuka. |
| `AMBANG_TELAPAK_TERBUKA` | `1.6` | Sensitivitas bukaan jari terhadap ukuran telapak tangan. |
| `PENGALI_WARNA_BGR` | `(1.0, 1.0, 1.0)` | Warna elemen Rasengan — ubah ke `(0.2, 0.45, 1.35)` untuk Rasengan merah ala chakra Kyuubi. |

---

## Struktur Proyek

```text
.
├── rasengan.py           # Skrip utama deteksi tangan & render VFX Rasengan
├── rasengan_vfx.png      # Aset tekstur pusaran angin Rasengan
├── hand_landmarker.task  # Model MediaPipe HandLandmarker
└── README.md             # Dokumentasi proyek
```
