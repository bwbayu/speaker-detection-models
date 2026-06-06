# Perbandingan Model Deteksi Pembicara (Active Speaker Detection)

Dokumen ini menjelaskan dan membandingkan model untuk menjawab pertanyaan *"siapa yang sedang bicara di video?"*. Semua diuji pada video yang sama (`combined.mp4`, 10 menit, 720p, ada audio).

> **Keputusan akhir:** kita mempertahankan **3 model** — **Light-ASD**, **TalkNet-ASD**, dan **VSDLM**. Model keempat (**lip-movement-net**) sempat dicoba tetapi **tidak dilanjutkan** karena hasilnya kurang baik (lihat §4), dan semua filenya sudah dihapus.

## Dua kategori besar

| Kategori | Pertanyaan yang dijawab | Pakai audio? | Model |
|---|---|---|---|
| **Audio-visual** | *"Apakah wajah ini yang menghasilkan suara saat ini?"* | ✅ Ya (gerak mulut **+** audio) | Light-ASD, TalkNet-ASD |
| **Visual-only** | *"Apakah mulut ini bergerak seperti sedang bicara?"* | ❌ Tidak (hanya gerak bibir) | VSDLM (~~lip-movement-net~~ — tidak dilanjutkan) |

> **Inti perbandingan:** model audio-visual tahu apakah suara benar-benar keluar; model visual-only **tidak**. Maka pada kasus seperti suara dari luar layar, suara latar, mengunyah, menguap, atau komat-kamit tanpa suara, hasil keduanya bisa berbeda. Perbedaan itulah yang menarik untuk dibandingkan.

## Tabel ringkasan model

| Model | Tipe | Tahun | Output | Ukuran model | Kecepatan | Status di mesin ini |
|---|---|---|---|---|---|---|
| **Light-ASD** | Audio-visual | CVPR 2023 | Video, kotak hijau=bicara / merah=tidak | Sangat kecil (±1,02 jt parameter) | Sangat cepat (±7 mnt utk 10 mnt video) | ✅ Dipertahankan |
| **TalkNet-ASD** | Audio-visual | ACM MM 2021 | Video, kotak hijau=bicara / merah=tidak | Besar (belasan juta parameter) | Lebih lambat (±10 mnt) | ✅ Dipertahankan |
| **VSDLM** | Visual-only | 2025 | Video, kotak mulut hijau=open / merah=closed (+ probabilitas) | Klasifier mulut sangat kecil (172 KB–6,4 MB) + detektor ±40 MB | Cepat (±42 ms/frame, ±13 mnt) | ✅ Dipertahankan |
| **lip-movement-net** | Visual-only | (lama, RNN) | Probabilitas speech/silence per jendela 25-frame | Model `.h5` kecil | ❌ Dicoba, **tidak dilanjutkan** (hasil kurang baik, file dihapus) |

---

## 1. Light-ASD (audio-visual) — *ringan & cepat*

- **Tujuan desain:** versi ringan dari ide TalkNet. Hanya **±1,02 juta parameter** (terlihat di log run kita: `Model para number = 1.02`).
- **Cara kerja:** encoder dua cabang yang ringan (konvolusi murah) untuk audio dan visual, lalu penggabungan + modeling temporal yang sederhana/efisien — **tanpa attention yang mahal**.
- **Hasil:** akurasi setara/sedikit lebih tinggi dari TalkNet pada AVA-ActiveSpeaker, tapi jauh lebih kecil dan cepat. Cocok untuk real-time / perangkat terbatas.
- **Output:** video `video_out.avi` dengan kotak hijau (bicara) / merah (tidak) + skor per-frame.

## 2. TalkNet-ASD (audio-visual) — *fokus akurasi*

- **Tujuan desain:** modeling kaya untuk akurasi tinggi; jadi salah satu baseline ASD paling populer.
- **Cara kerja:** encoder audio & visual yang lebih berat, lalu **cross-attention audio↔visual** (audio "memperhatikan" visual dan sebaliknya) + **self-attention temporal** untuk konteks jangka panjang.
- **Konsekuensi:** representasi lebih kaya, **akurasi tinggi**, tapi **parameter & komputasi lebih besar → lebih lambat**.
- **Output:** sama formatnya dengan Light-ASD (kotak hijau/merah + skor).

### Light-ASD vs TalkNet: persamaan & perbedaan

**Persamaan (pipeline-nya hampir identik — Light-ASD memang dibangun di atas kode TalkNet):**
1. Ekstraksi video (25 fps) + audio (16 kHz mono) via ffmpeg.
2. Scene detection (PySceneDetect).
3. Deteksi wajah **S3FD** (bobot `sfd_face.pth` yang sama persis di kedua repo).
4. Face tracking antar-frame jadi "track" per orang.
5. Crop klip wajah (224×224) + potongan audio per track.
6. **Inferensi ASD** → skor bicara.
7. Visualisasi kotak hijau/merah ke video.

**Perbedaan inti** ada hanya di langkah 6 (model di tengah): TalkNet pakai cross-attention + self-attention (berat, akurat); Light-ASD pakai encoder ringan + fusi sederhana (kecil, cepat).

**Analogi:** TalkNet = mesin besar yang teliti tapi boros; Light-ASD = mesin kecil hemat yang dirancang ulang agar hasilnya setara tapi jauh lebih ngebut.

---

## 3. VSDLM (visual-only) — *mulut terbuka vs tertutup*

- **Repo:** https://github.com/PINTO0309/VSDLM — "Visual-only speech detection driven by lip movements" (2025, MIT).
- **Penting:** VSDLM **tidak memakai audio sama sekali**. Ia hanya melihat **gerak/bentuk mulut** dan mengklasifikasikan **mulut terbuka (open) vs tertutup (closed)** per-frame.
- **Cara kerja (dua tahap, semua ONNX):**
  1. **Detektor wholebody** `deimv2_dinov3_s_wholebody34...onnx` (model DEIMv2-Wholebody34, ±40 MB) mendeteksi tubuh, kepala, wajah, mulut, tangan, dll. dalam satu video.
  2. Region mulut di-crop, lalu **klasifier VSDLM** (CNN depthwise-separable yang sangat ringan; varian P→L, 112 KB s/d 6,4 MB) menghasilkan **probabilitas `prob_open`** → label **Open** jika ≥ 0,5, selain itu **Closed**.
- **Akurasi (dari paper, dataset GRID/Lombard):** varian `L` punya F1 0,9891 dengan latency CPU ±0,91 ms. Kita pakai varian **`vsdlm_l.onnx`** (paling akurat).
- **Output:** video dengan kotak. Warna kotak mulut: **hijau = open**, **merah = closed**.

**Perbedaan utama dengan model audio-visual (Light-ASD/TalkNet):**
- VSDLM hanya tahu *"mulut bergerak/terbuka?"*, bukan *"suaranya benar keluar?"*. Maka:
  - Mengunyah, menguap, tersenyum, atau komat-kamit tanpa suara → bisa **false positive "open"** (dikira bicara padahal tidak).
  - Sebaliknya, suara dari luar layar tidak akan terdeteksi karena tidak ada gerak mulut yang terlihat.
- Output VSDLM adalah sinyal **open/closed per-frame**, bukan langsung label "bicara". Untuk jadi sinyal "bicara" sebenarnya perlu agregasi sepanjang waktu (mis. pola buka-tutup yang konsisten).

**Catatan kustomisasi tampilan (atas permintaan):** dari banyak kotak/keypoint bawaan, output kita disederhanakan agar **hanya menampilkan 3 kotak**: kotak **tubuh/orang** (label "Adult"), kotak **wajah (face)**, dan kotak **mulut** (hijau=open / merah=closed). Sisanya (kepala, mata, hidung, telinga, tangan, titik keypoint, ID tracking, jarak kepala) dimatikan.

---

## 4. lip-movement-net (visual-only) — *RNN atas jarak bibir* — ❌ dicoba, tidak dilanjutkan

- **Repo:** https://github.com/sachinsdate/lip-movement-net — paling tua (Keras/TensorFlow + dlib).
- **Cara kerja:** sebuah **RNN** memantau **jarak buka bibir** selama jendela geser 25-frame (±1 detik), lalu mengeluarkan probabilitas **(speech, silence)** per jendela.
- **Beda dengan VSDLM:** VSDLM menilai *satu frame* (open/closed), sedangkan lip-movement-net menilai *pola gerak sepanjang ±1 detik*. Outputnya per-jendela, bukan per-frame.
- **Kenapa tidak dilanjutkan:** model & stack-nya sudah sangat tua sehingga butuh banyak tambalan agar jalan di lingkungan modern (impor Keras lama, `scipy.misc.imresize` yang sudah dihapus, loop demo tak berujung). Setelah dijalankan, **kualitas hasilnya kurang baik** pada video kita — deteksi wajah dlib (HOG) sering gagal pada adegan wide-shot (wajah kecil), dan secara keseluruhan kalah jauh dibanding 3 model lain. Maka diputuskan **berhenti** dan semua file/folder + environment-nya **dihapus**.

---

## 5. Catatan dari eksperimen di mesin ini

- **Light-ASD + TalkNet** berbagi satu environment (venv `env\`, Python 3.12 + PyTorch CUDA, RTX 3060). Perbaikan portabilitas yang sama dipakai keduanya: `np.int` (dihapus di NumPy modern) → `int`, dan pemisahan path `split('/')` yang rusak di Windows → `os.path.basename`.
- **Input wajib ada audio:** versi awal `combined.mp4` tidak punya track audio sehingga pipeline audio-visual gagal; setelah versi ber-audio dipakai, Light-ASD & TalkNet jalan normal.
- **Light-ASD:** 10 menit selesai ±7 menit, **148 face track**.
- **TalkNet:** 10 menit selesai ±10 menit (lebih lambat), **148 face track** — sama persis karena detektor S3FD identik.
- **Kesepakatan hasil:** pada frame menit ke-5, Light-ASD & TalkNet sama-sama menandai orang yang sama sebagai *tidak bicara* (skor −0,1 vs −0,2) — konsisten.
- **VSDLM** memakai environment terpisah (dikelola **`uv`**, Python 3.11.12, onnxruntime-gpu), sesuai anjuran karena dependensinya bentrok dengan repo lain. Dua kendala yang diperbaiki:
  1. CUDA EP onnxruntime gagal load karena `cudnn64_9.dll` hilang → PATH diarahkan ke DLL CUDA/cuDNN yang sudah ada di torch milik venv `env\`.
  2. Demo membuka jendela `cv2.imshow` tiap frame → ditambah penjaga `VSDLM_HEADLESS` agar bisa jalan tanpa jendela (di latar belakang).

## 6. Lokasi output hasil run

| Model | Klip 60 detik | Video penuh 10 menit |
|---|---|---|
| Light-ASD | `Light-ASD/demo/0001/pyavi/video_out.avi` | `Light-ASD/demo/0002/pyavi/video_out.avi` |
| TalkNet-ASD | `TalkNet-ASD/demo/001/pyavi/video_out.avi` | `TalkNet-ASD/demo/002/pyavi/video_out.avi` |
| VSDLM (3 kotak: body/face/mouth) | `VSDLM/vsdlm_0001_custom_out.mp4` | `VSDLM/vsdlm_0002_custom_out.mp4` |
