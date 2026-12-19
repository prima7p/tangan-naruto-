import math
import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

# === PENGATURAN UTAMA JUTSU RASENGAN (bisa diubah sesuai gaya Hokage-mu!) ===
# Kecepatan isi Chakra saat telapak tangan terbuka (default: 0.03)
KECEPATAN_CHAKRA = 0.03

# Ambang "telapak terbuka" dari rasio jarak ujung jari vs ukuran telapak (default: 1.6)
AMBANG_TELAPAK_TERBUKA = 1.6

# Pengali warna BGR Rasengan: (1.0, 1.0, 1.0) = biru asli, ubah ke (0.2, 0.45, 1.35) untuk merah Kyuubi!
PENGALI_WARNA_BGR = (1.0, 1.0, 1.0)

# Ukuran buffer internal VFX agar pusaran angin & serat Chakra tetap ringan saat 2 tangan aktif
UKURAN_VFX = 320
RADIUS_BOLA_VFX = 93.0 
ORBIT_SERAT_DALAM = [
    (0.92, 0.36, 0.0, 3.8, 175),
    (0.89, 0.52, 42.0, -3.2, 160),
    (0.94, 0.30, 88.0, 4.3, 170),
    (0.86, 0.65, 134.0, -2.9, 155),
    (0.91, 0.44, 178.0, 3.5, 165),
    (0.84, 0.58, 226.0, -3.7, 155),
    (0.95, 0.85, 272.0, 4.6, 170),
    (0.90, 0.74, 316.0, -4.1, 150),
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VFX_IMAGE_PATH = os.path.join(BASE_DIR, "rasengan_vfx.png")
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


def muat_lapisan_vfx_rasengan():

    pusat = (UKURAN_VFX - 1) * 0.5
    yy, xx = np.ogrid[0:UKURAN_VFX, 0:UKURAN_VFX]
    dist = np.sqrt((xx - pusat) ** 2 + (yy - pusat) ** 2).astype(np.float32)
    u = dist / RADIUS_BOLA_VFX

    masker_dalam = np.clip((1.06 - u) / 0.16, 0.0, 1.0).astype(np.float32)
    masker_serat = np.clip((0.98 - u) / 0.09, 0.0, 1.0).astype(np.float32)
    inti_denyut = np.exp(-((u / 0.30) ** 2)).astype(np.float32)

    if os.path.exists(VFX_IMAGE_PATH):
        raw = cv2.imread(VFX_IMAGE_PATH, cv2.IMREAD_COLOR)
        if raw is not None:
            vfx = cv2.resize(raw, (UKURAN_VFX, UKURAN_VFX), interpolation=cv2.INTER_AREA).astype(np.float32)
            # Pisahkan bola inti & pusaran angin luar dalam uint8 agar rotasi OpenCV super kencang!
            bobot_inti = masker_dalam[:, :, np.newaxis]
            vfx_inti = np.clip(vfx * bobot_inti, 0, 255).astype(np.uint8)
            vfx_angin = np.clip(vfx * (1.0 - 0.62 * bobot_inti), 0, 255).astype(np.uint8)
            return vfx_inti, vfx_angin, masker_serat, inti_denyut

    # Cadangan prosedural jika file rasengan_vfx.png tidak ditemukan
    vfx_inti = np.zeros((UKURAN_VFX, UKURAN_VFX, 3), dtype=np.float32)
    bola = np.exp(-((u / 0.95) ** 2.4)).astype(np.float32)
    vfx_inti[:, :, 0] = bola * 255.0
    vfx_inti[:, :, 1] = bola * 210.0
    vfx_inti[:, :, 2] = bola * 95.0
    vfx_angin = (vfx_inti * 0.35).astype(np.uint8)
    return vfx_inti.astype(np.uint8), vfx_angin, masker_serat, inti_denyut


VFX_INTI, VFX_ANGIN, MASKER_SERAT, INTI_DENYUT = muat_lapisan_vfx_rasengan()


def siapkan_model_tangan():
    # Panggil gulungan model tangan dari awan menggunakan Kuchiyose no Jutsu jika belum ada!
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model tangan MediaPipe dengan Kuchiyose no Jutsu, Dattebayo!...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Gulungan model tangan siap digunakan!")


def jarak_2d(a, b):
    # Hitung jarak dua titik aliran Chakra di telapak tangan
    return math.hypot(a.x - b.x, a.y - b.y)


def apakah_menghadap_telapak(landmarks, label_tangan):
    # Pastikan yang menghadap kamera adalah TELAPAK tangan, bukan punggung tangan!
    pergelangan = landmarks[0]
    ukuran_telapak = jarak_2d(pergelangan, landmarks[9])
    if ukuran_telapak < 1e-4:
        return False

    # Cross product 2D vektor pergelangan->telunjuk (5) dan pergelangan->kelingking (17)
    ux = landmarks[5].x - pergelangan.x
    uy = landmarks[5].y - pergelangan.y
    vx = landmarks[17].x - pergelangan.x
    vy = landmarks[17].y - pergelangan.y
    norm_z = (ux * vy - uy * vx) / (ukuran_telapak * ukuran_telapak)

    if label_tangan == "Left":
        return norm_z > 0.12
    return norm_z < -0.12


def apakah_telapak_terbuka(landmarks, label_tangan):
    # Cek dulu: kalau punggung tangan yang menghadap kamera, jangan keluarkan Rasengan!
    if not apakah_menghadap_telapak(landmarks, label_tangan):
        return False

    # Telapak dianggap terbuka kalau jarak ujung jari ke pergelangan cukup jauh dibanding ukuran telapak
    pergelangan = landmarks[0]
    pangkal_tengah = landmarks[9]
    ukuran_telapak = jarak_2d(pergelangan, pangkal_tengah)

    if ukuran_telapak < 1e-4:
        return False

    # Rata-rata jarak 4 ujung jari (telunjuk, tengah, manis, kelingking) ke pergelangan
    ujung_jari = (8, 12, 16, 20)
    rata_ujung = sum(jarak_2d(landmarks[idx], pergelangan) for idx in ujung_jari) / len(ujung_jari)

    return (rata_ujung / ukuran_telapak) > AMBANG_TELAPAK_TERBUKA


def hitung_posisi_telapak(landmarks, lebar, tinggi):
    # Pusat Rasengan ada di rata-rata titik pergelangan (0) dan pangkal jari (5, 9, 13, 17)
    titik_telapak = (0, 5, 9, 13, 17)
    pusat_x = int(sum(landmarks[i].x for i in titik_telapak) / len(titik_telapak) * lebar)
    pusat_y = int(sum(landmarks[i].y for i in titik_telapak) / len(titik_telapak) * tinggi)

    # Ukuran telapak dalam piksel agar bola Rasengan ikut membesar saat tangan mendekat ke kamera
    x0, y0 = landmarks[0].x * lebar, landmarks[0].y * tinggi
    x9, y9 = landmarks[9].x * lebar, landmarks[9].y * tinggi
    ukuran_telapak_px = math.hypot(x9 - x0, y9 - y0)

    return pusat_x, pusat_y, ukuran_telapak_px


def putar_lapisan(gambar, sudut_derajat, skala=1.0):
    # Putar pusaran angin dan bola Chakra Rasengan secara mulus dari titik pusatnya
    pusat = (UKURAN_VFX * 0.5, UKURAN_VFX * 0.5)
    matriks = cv2.getRotationMatrix2D(pusat, sudut_derajat, skala)
    return cv2.warpAffine(
        gambar,
        matriks,
        (UKURAN_VFX, UKURAN_VFX),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def render_sprite_rasengan(fase_waktu):
    # Gabungkan 2 pusaran angin Fuuton luar + bola inti berkecepatan tinggi + serat 3D hidup!
    napas_angin = 1.0 + 0.045 * math.sin(fase_waktu * 3.2)
    angin_utama = putar_lapisan(VFX_ANGIN, (fase_waktu * 95.0) % 360.0, napas_angin)
    angin_silang = putar_lapisan(VFX_ANGIN, (-fase_waktu * 52.0 + 110.0) % 360.0, 1.98 - napas_angin)

    # Bola inti berputar jauh lebih kencang seperti kompresi Chakra tingkat Hokage!
    bola_inti = putar_lapisan(VFX_INTI, (-fase_waktu * 215.0) % 360.0, 1.0)

    # Tambahkan serat pusaran 3D hidup di dalam bola agar benang putihnya terus menganyam dinamis
    pusat = int(UKURAN_VFX * 0.5)
    kanvas_serat = np.zeros((UKURAN_VFX, UKURAN_VFX), dtype=np.uint8)
    for idx, (ax_a, ax_b, sudut0, kec, terang) in enumerate(ORBIT_SERAT_DALAM):
        sudut = (sudut0 + fase_waktu * kec * 32.0) % 360.0
        goyang = 1.0 + 0.04 * math.sin(fase_waktu * 4.0 + idx)
        sa = max(2, int(round(RADIUS_BOLA_VFX * ax_a * goyang)))
        sb = max(2, int(round(RADIUS_BOLA_VFX * ax_b * (2.0 - goyang))))
        cv2.ellipse(kanvas_serat, (pusat, pusat), (sa, sb), sudut, 0, 360, terang, 1, lineType=cv2.LINE_AA)

    serat_halus = cv2.GaussianBlur(kanvas_serat, (3, 3), 0).astype(np.float32) * (1.0 / 255.0) * MASKER_SERAT

    # Satukan lapisan angin luar, bola inti, serat 3D, dan denyut cahaya inti putih-sian
    angin_silang_skala = (angin_silang.astype(np.uint16) * 184 >> 8).astype(np.uint8)
    gabung = np.maximum(np.maximum(angin_utama, angin_silang_skala), bola_inti).astype(np.float32)

    denyut = (0.18 + 0.10 * math.sin(fase_waktu * 7.5)) * INTI_DENYUT
    tambahan_cahaya = (serat_halus * 125.0 + denyut * 255.0)[:, :, np.newaxis]
    gabung = np.clip(gabung + tambahan_cahaya, 0.0, 255.0)

    # Terapkan pengali warna jika pengguna ingin memodifikasi elemen Chakra (mis. merah Kyuubi)
    if PENGALI_WARNA_BGR != (1.0, 1.0, 1.0):
        skala_bgr = np.array(PENGALI_WARNA_BGR, dtype=np.float32).reshape((1, 1, 3))
        gabung = np.clip(gabung * skala_bgr, 0.0, 255.0)

    return gabung


def gambar_rasengan(frame, cx, cy, radius, fase_waktu, vfx_tpl=None):
    # Pancarkan bola Rasengan berefek pusaran angin ke telapak tangan shinobi, Dattebayo!
    tinggi, lebar = frame.shape[:2]
    r = max(14.0, float(radius))
    skala = r / RADIUS_BOLA_VFX
    ukuran_target = max(20, int(round(UKURAN_VFX * skala)))
    setengah = ukuran_target // 2

    x_awal, y_awal = cx - setengah, cy - setengah
    x_akhir, y_akhir = x_awal + ukuran_target, y_awal + ukuran_target

    fx1, fy1 = max(0, x_awal), max(0, y_awal)
    fx2, fy2 = min(lebar, x_akhir), min(tinggi, y_akhir)
    if fx2 <= fx1 or fy2 <= fy1:
        return

    if vfx_tpl is None:
        vfx_tpl = render_sprite_rasengan(fase_waktu)
    vfx_ubah = cv2.resize(vfx_tpl, (ukuran_target, ukuran_target), interpolation=cv2.INTER_LINEAR)

    sx1, sy1 = fx1 - x_awal, fy1 - y_awal
    sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)
    vfx_potong = vfx_ubah[sy1:sy2, sx1:sx2]

    # Premultiplied Alpha Glow: latar hitam 100% hilang tanpa bayangan abu-abu, biru angin tetap menyala!
    roi = frame[fy1:fy2, fx1:fx2].astype(np.float32)
    alpha = np.max(vfx_potong, axis=2, keepdims=True) * (0.94 / 255.0)
    hasil = roi * (1.0 - alpha) + vfx_potong

    frame[fy1:fy2, fx1:fx2] = np.clip(hasil, 0, 255).astype(np.uint8)


def mulai_latihan_rasengan():
    # Siapkan model tangan untuk 1 tangan saja agar deteksi super fokus & ringan, Dattebayo!
    siapkan_model_tangan()

    opsi = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    kamera = cv2.VideoCapture(0)
    if not kamera.isOpened():
        print("Kamera tidak terdeteksi! Pastikan webcam aktif, Dattebayo!")
        return

    chakra = 0.0
    fase_waktu = 0.0

    print("Kamera aktif! Buka telapak tangan ke kamera untuk memanggil Rasengan. Tekan 'Q' untuk keluar.")

    with vision.HandLandmarker.create_from_options(opsi) as detektor:
        while True:
            berhasil, frame = kamera.read()
            if not berhasil:
                break

            # Balik gambar seperti cermin agar gerakan tangan terasa alami
            frame = cv2.flip(frame, 1)
            tinggi, lebar = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            hasil = detektor.detect(mp_img)

            tangan_valid = False
            if hasil.hand_landmarks:
                label_tangan = "Left"
                if hasil.handedness and hasil.handedness[0]:
                    label_tangan = hasil.handedness[0][0].category_name
                tangan_valid = apakah_telapak_terbuka(hasil.hand_landmarks[0], label_tangan)

            if tangan_valid:
                # Telapak terbuka menghadap kamera: isi Chakra dan putar pusaran angin Rasengan!
                chakra = min(1.0, chakra + KECEPATAN_CHAKRA)
                fase_waktu += 0.035 + chakra * 0.03

                cx, cy, ukuran_telapak_px = hitung_posisi_telapak(hasil.hand_landmarks[0], lebar, tinggi)
                radius = max(16.0, ukuran_telapak_px * 0.68 * chakra)
                gambar_rasengan(frame, cx, cy, radius, fase_waktu)
            else:
                # Punggung tangan, kepalan tangan, atau tangan hilang: Rasengan langsung menghilang!
                chakra = 0.0

            cv2.imshow("Rasengan Jutsu - Dattebayo!", frame)

            tombol = cv2.waitKey(1) & 0xFF
            if tombol in (ord("q"), 27):
                # Latihan selesai, tutup gerbang kamera Hokage!
                break

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    mulai_latihan_rasengan()
