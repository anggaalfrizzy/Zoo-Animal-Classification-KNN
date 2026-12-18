# Klasifikasi Kelompok Hewan dengan KNN

Aplikasi web Flask untuk Tugas Akhir 10 (Pembelajaran Mesin). Pengguna memilih ciri fisik dan biologis hewan, lalu model K-Nearest Neighbors (K = 3, jarak Euclidean, StandardScaler) menentukan kelompoknya: Mamalia, Burung, Reptil, Ikan, Amfibi, Serangga, atau Invertebrata lain.

Dataset: [Zoo Animal Classification](https://www.kaggle.com/datasets/uciml/zoo-animal-classification) (101 hewan, 16 ciri).

## Menjalankan di komputer

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Buka http://localhost:5000.

## Struktur

```
app.py              server Flask (halaman, /predict, /health)
train_model.py      melatih ulang model: python train_model.py
data/zoo.csv        dataset
model/              knn_model.pkl, scaler.pkl, meta.pkl
templates/          index.html
static/             style.css, app.js
Procfile            perintah start untuk Railway
```

Jika file di `model/` tidak cocok dengan versi scikit-learn di server, aplikasi otomatis melatih ulang dari `data/zoo.csv` saat start.

## Deploy ke Railway

1. Push folder ini ke repositori GitHub.
2. Di Railway: New Project, Deploy from GitHub repo, pilih repositori ini.
3. Setelah build selesai, buka Settings, Networking, Generate Domain.
4. Cek `https://<domain-kamu>/health`, harus menampilkan `{"status":"ok"}`.

Railway membaca `requirements.txt` dan `Procfile`; tidak perlu pengaturan tambahan.
