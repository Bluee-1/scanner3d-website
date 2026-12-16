# Web 3D Scanner
 
Ubah beberapa foto sebuah objek menjadi model 3D siap cetak (`.STL`) langsung dari browser. Tidak perlu aplikasi khusus atau alat scan: cukup kamera HP atau foto dari galeri.
 
Rekonstruksi 3D dijalankan di server (FastAPI) memakai **VGGT** untuk estimasi geometri, **rembg** untuk menghapus latar, lalu **Open3D** dan **Trimesh** untuk membentuk mesh dan mengekspornya.
 
## Fitur
 
- Ambil foto langsung dari kamera browser, pilih dari galeri, atau drag & drop. Maksimal **8 foto** per scan.
- Latar belakang objek dihapus otomatis sebelum direkonstruksi.
- Antrean job berurutan dengan pesan progres yang bisa dipantau dari UI.
- Viewer 3D interaktif (rotate, zoom, mode wireframe) berbasis Three.js.
- Unduh hasil sebagai **STL** (untuk slicer) atau **GLB** (berwarna).
- Mode terang/gelap dan tampilan responsif.
 
## Cara kerja
 
```
Foto (1-8) -> rembg (hapus latar) -> VGGT (pose kamera + titik 3D)
           -> filter point cloud   -> Open3D (Poisson + tutup alas + smoothing)
           -> Trimesh (perbaiki mesh, skala) -> .stl + .glb
```
 
1. **Background removal**: `rembg` (model `isnet-general-use`) membuat mask objek per foto.
2. **Rekonstruksi**: `VGGT-1B` memprediksi pose kamera dan `world_points` dari seluruh foto sekaligus.
3. **Point cloud**: titik difilter berdasarkan mask, confidence, dan outlier.
4. **Mesh**: Poisson surface reconstruction di Open3D, alas objek yang tidak terfoto ditutup secara sintetis, lalu di-smoothing dan diberi warna vertex.
5. **Ekspor**: Trimesh memperbaiki mesh, mengambil komponen terbesar, menormalkan ukuran, dan menulis `.stl` serta `.glb`.
 
## Struktur proyek
 
```
.
├── backend/
│   ├── main.py            # FastAPI: endpoint, antrean job, static outputs & frontend
│   ├── processor.py       # Pipeline rembg -> VGGT -> Open3D -> Trimesh
│   ├── requirements.txt
│   ├── vggt/              # Kode model VGGT (Meta), lengkap dengan lisensinya
│   ├── uploads/           # Foto sementara (dihapus setelah job selesai)
│   └── outputs/           # Hasil .stl / .glb
├── frontend/
│   ├── index.html         # Landing page
│   ├── scan.html          # Halaman scan: kamera, upload, viewer
│   ├── css/style.css
│   ├── js/                # app.js, camera.js, viewer.js, ui.js
│   └── assets/sample.stl
├── colab_server.ipynb     # Menjalankan backend di Google Colab + Cloudflare Tunnel
└── README.md
```
 
## Menjalankan secara lokal
 
**Prasyarat**
 
- Python 3.11 atau lebih baru (versi paket di `requirements.txt` cukup baru).
- Koneksi internet saat pertama kali jalan: bobot VGGT-1B (ukuran besar, beberapa GB) dan model rembg diunduh otomatis ke `backend/.cache/`.
- GPU NVIDIA dengan CUDA sangat disarankan. Tanpa GPU tetap jalan di CPU, tetapi jauh lebih lambat.
 
**Langkah**
 
```bash
git clone https://github.com/Bluee-1/scanner3d-website.git
cd scanner3d-website/backend
 
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
 
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```
 
Buka `http://localhost:8000`. Backend juga menyajikan folder `frontend/`, jadi tidak perlu server terpisah.
 
> `requirements.txt` memakai PyTorch versi **CPU**. Untuk GPU, pasang PyTorch + torchvision build CUDA dari [pytorch.org](https://pytorch.org/get-started/locally/) sebelum atau sesudah `pip install`, lalu pastikan versinya cocok dengan CUDA kamu.
 
> Akses kamera di browser hanya berfungsi lewat **HTTPS** atau `localhost`. Jika dibuka lewat alamat IP biasa (misalnya dari HP di jaringan yang sama), kamera tidak akan terbuka, tetapi **Upload from Gallery** tetap bisa dipakai.
 
Saat server menyala, model dimuat di background. Pantau statusnya di `http://localhost:8000/health` (`models`: `loading` -> `ready`). Scan pertama bisa lama jika model belum selesai dimuat.
 
## Menjalankan di Google Colab
 
Notebook `colab_server.ipynb` menjalankan backend + frontend di Colab dan membuka satu link publik lewat Cloudflare Tunnel.
 
1. Buka notebook di Colab, lalu pilih **Runtime -> Change runtime type -> T4 GPU**.
2. Pilih sumber kode: folder di Google Drive (`USE_GOOGLE_DRIVE = True`) atau clone repo ini (`USE_GOOGLE_DRIVE = False`).
3. Jalankan semua cell. Link `*.trycloudflare.com` akan tercetak di output, lalu bagikan atau buka link tersebut.
 
Notebook hanya memasang dependency yang diperlukan agar PyTorch CUDA bawaan Colab tidak tertimpa.
 
## Konfigurasi
 
Atur lewat environment variable sebelum menjalankan server.
 
| Variabel | Default | Fungsi |
| --- | --- | --- |
| `PRELOAD_MODELS` | `1` | Muat model saat server start. Isi `0` untuk lazy load di scan pertama. |
| `VGGT_MODEL_ID` | `facebook/VGGT-1B` | Repo Hugging Face untuk bobot VGGT. |
| `VGGT_WEIGHTS_PATH` | `backend/.cache/model.safetensors` | Path bobot lokal. Jika file ada, tidak perlu mengunduh. |
| `REMBG_MODEL_NAME` | `isnet-general-use` | Model rembg untuk menghapus latar. |
| `SCAN_MAX_INPUT_PX` | `1280` | Sisi terpanjang foto sebelum diproses rembg. |
| `VGGT_TARGET_SIZE` | `518` | Resolusi input ke VGGT (dibulatkan ke kelipatan 14). |
| `POISSON_DEPTH` | `8` | Kedalaman Poisson. Lebih tinggi = lebih detail, lebih berat. |
| `SCAN_TARGET_SIZE_MM` | `100.0` | Panjang sisi terpanjang model hasil, dalam mm. |
 
## API
 
| Method | Endpoint | Keterangan |
| --- | --- | --- |
| `GET` | `/health` | Status server dan model (`idle` / `loading` / `ready` / `error`). |
| `POST` | `/api/scan` | Upload 1-8 foto (`multipart/form-data`, field `images`). Mengembalikan `job_id`. |
| `GET` | `/api/scan/{job_id}` | Status job: `queued`, `processing`, `completed`, `failed`, atau `not_found`. |
| `GET` | `/outputs/{job_id}.stl` | Unduh hasil STL. |
| `GET` | `/outputs/{job_id}.glb` | Unduh hasil GLB. |
 
Contoh:
 
```bash
curl -F "images=@foto1.jpg" -F "images=@foto2.jpg" -F "images=@foto3.jpg" \
     http://localhost:8000/api/scan
# {"job_id":"a1b2c3d4e5f6","status":"queued"}
 
curl http://localhost:8000/api/scan/a1b2c3d4e5f6
```
 
Format foto yang diterima: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`. Dokumentasi interaktif FastAPI tersedia di `/docs`.
 
Jika frontend dibuka dari origin lain (misalnya `localhost:5500`), backend otomatis diarahkan ke `http://localhost:8000`. Untuk backend di alamat lain, tambahkan parameter `?api=`:
 
```
http://localhost:5500/scan.html?api=https://alamat-backend-kamu
```
 
## Tips foto
 
- Gunakan **6-8 foto** yang saling tumpang tindih, mengelilingi objek dari berbagai sudut.
- Pegang kamera dalam posisi **tegak**. Orientasi model diperkirakan dari posisi kamera, jadi foto yang miring bisa membuat model ikut miring.
- Pastikan objek terlihat jelas dan terpisah dari latar agar penghapusan background bersih.
- Pencahayaan yang merata membantu hasil rekonstruksi.
 
## Keterbatasan
 
- **Ukuran model dinormalisasi.** Hasil diskalakan sehingga sisi terpanjang sama dengan `SCAN_TARGET_SIZE_MM` (default 100 mm), jadi angka dimensi di UI bukan ukuran asli objek. Skalakan ulang di slicer sesuai ukuran sebenarnya sebelum mencetak.
- Bagian alas objek yang tidak terfoto ditutup secara sintetis, jadi bentuknya hanya perkiraan.
- Status job disimpan di memori. Jika server restart, `job_id` lama tidak bisa dicek lagi.
- Job diproses satu per satu, jadi scan yang antre harus menunggu giliran.
- CORS terbuka untuk semua origin dan tidak ada autentikasi. Pertimbangkan ini sebelum mengekspos server ke publik, misalnya lewat tunnel.
 
## Teknologi
 
- **Backend:** Python, FastAPI, Uvicorn, PyTorch, Open3D, Trimesh, rembg, SciPy
- **Model:** [VGGT-1B](https://github.com/facebookresearch/vggt) (Meta AI / Visual Geometry Group, Oxford), rembg `isnet-general-use`
- **Frontend:** HTML, CSS, JavaScript vanilla, [Three.js](https://threejs.org/) (via CDN)
 
## Lisensi dan kredit
 
- Folder `backend/vggt/` berisi kode VGGT dari Meta dan tunduk pada lisensi aslinya di [`backend/vggt/LICENSE.txt`](backend/vggt/LICENSE.txt). Baca lisensi tersebut (termasuk Acceptable Use Policy) sebelum memakai atau mendistribusikan ulang, terutama untuk keperluan komersial.
- Terima kasih kepada tim [VGGT](https://github.com/facebookresearch/vggt), [rembg](https://github.com/danielgatis/rembg), [Open3D](https://www.open3d.org/), [Trimesh](https://trimesh.org/), dan [Three.js](https://threejs.org/).
 
