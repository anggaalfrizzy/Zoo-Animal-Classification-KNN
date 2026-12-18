import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train_model import FEATURES, NAMA_KELAS, train

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"

app = Flask(__name__)

DESKRIPSI = {
    1: "Berdarah panas, menyusui anaknya, dan pada umumnya berambut.",
    2: "Berbulu dan bersayap, berkembang biak dengan bertelur.",
    3: "Bersisik dan berdarah dingin, bernapas dengan paru-paru.",
    4: "Hidup di air, bersirip, dan bernapas dengan insang.",
    5: "Kulit lembap dan hidup di dua alam, di air dan di darat.",
    6: "Tubuh beruas dengan enam kaki, tanpa tulang belakang.",
    7: "Tanpa tulang belakang, misalnya kepiting, gurita, dan kerang.",
}

# Ciri yang ditampilkan di formulir: (kunci, judul, keterangan)
GRUPFITUR = [
    {
        "judul": "Tubuh",
        "fitur": [
            ("hair", "Berambut", "Rambut atau bulu halus di tubuh"),
            ("feathers", "Berbulu", "Bulu seperti pada burung"),
            ("fins", "Bersirip", "Punya sirip untuk berenang"),
            ("tail", "Berekor", "Punya ekor"),
            ("catsize", "Sebesar kucing atau lebih", "Ukuran tubuh dewasa"),
        ],
        "legs": True,
    },
    {
        "judul": "Cara hidup",
        "fitur": [
            ("aquatic", "Hidup di air", "Sebagian besar waktunya di dalam air"),
            ("airborne", "Dapat terbang", "Bisa melayang atau terbang di udara"),
            ("predator", "Pemangsa", "Memburu hewan lain"),
            ("breathes", "Bernapas dengan udara", "Bukan dengan insang"),
            ("venomous", "Berbisa", "Menghasilkan bisa atau racun"),
            ("domestic", "Dijinakkan", "Umum dipelihara manusia"),
        ],
    },
    {
        "judul": "Biologi",
        "fitur": [
            ("eggs", "Bertelur", "Berkembang biak lewat telur"),
            ("milk", "Menyusui", "Memberi susu pada anaknya"),
            ("toothed", "Bergigi", "Punya gigi"),
            ("backbone", "Bertulang belakang", "Punya tulang belakang"),
        ],
    },
]

KAKI_VALID = [0, 2, 4, 5, 6, 8]

CONTOH = [
    {"nama": "Kucing", "harapan": "Mamalia", "kode": 1, "legs": 4,
     "on": ["hair", "milk", "predator", "toothed", "backbone", "breathes", "tail", "domestic", "catsize"]},
    {"nama": "Elang", "harapan": "Burung", "kode": 2, "legs": 2,
     "on": ["feathers", "eggs", "airborne", "predator", "backbone", "breathes", "tail", "catsize"]},
    {"nama": "Ular", "harapan": "Reptil", "kode": 3, "legs": 0,
     "on": ["eggs", "predator", "toothed", "backbone", "breathes", "venomous", "tail"]},
    {"nama": "Ikan", "harapan": "Ikan", "kode": 4, "legs": 0,
     "on": ["eggs", "aquatic", "predator", "toothed", "backbone", "fins", "tail"]},
    {"nama": "Katak", "harapan": "Amfibi", "kode": 5, "legs": 4,
     "on": ["eggs", "aquatic", "predator", "toothed", "backbone", "breathes"]},
    {"nama": "Lebah", "harapan": "Serangga", "kode": 6, "legs": 6,
     "on": ["hair", "eggs", "airborne", "breathes", "venomous", "domestic"]},
    {"nama": "Gurita", "harapan": "Invertebrata lain", "kode": 7, "legs": 8,
     "on": ["eggs", "aquatic", "predator", "catsize"]},
]


def muat_model():
    """Muat model dari folder model/. Jika gagal (mis. beda versi
    scikit-learn), latih ulang dari data/zoo.csv."""
    try:
        knn = joblib.load(MODEL_DIR / "knn_model.pkl")
        scaler = joblib.load(MODEL_DIR / "scaler.pkl")
        meta = joblib.load(MODEL_DIR / "meta.pkl")
        contoh = pd.DataFrame([[0] * len(FEATURES)], columns=FEATURES)
        knn.predict(scaler.transform(contoh))
        return knn, scaler, meta
    except Exception:
        return train(save=True)


knn, scaler, meta = muat_model()


def ubah_nilai(kunci, nilai):
    if isinstance(nilai, bool):
        nilai = int(nilai)
    if not isinstance(nilai, int):
        raise ValueError(kunci)
    if kunci == "legs":
        if nilai not in KAKI_VALID:
            raise ValueError(kunci)
    elif nilai not in (0, 1):
        raise ValueError(kunci)
    return nilai


@app.get("/")
def index():
    return render_template(
        "index.html",
        grup=GRUPFITUR,
        kaki=KAKI_VALID,
        contoh=CONTOH,
        kelompok=NAMA_KELAS,
        k=meta["k"],
        n_train=meta["n_train"],
        n_total=meta["n_total"],
    )


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        baris = {f: ubah_nilai(f, data[f]) for f in FEATURES}
    except (KeyError, ValueError, TypeError):
        return jsonify(error="Data tidak lengkap atau tidak valid."), 400

    X = pd.DataFrame([baris], columns=FEATURES)
    Xs = scaler.transform(X)
    kode = int(knn.predict(Xs)[0])

    jarak, indeks = knn.kneighbors(Xs)
    tetangga = []
    for d, i in zip(jarak[0], indeks[0]):
        label = int(meta["label_latih"][i])
        tetangga.append({
            "nama": meta["nama_latih"][i],
            "kelompok": NAMA_KELAS[label],
            "jarak": round(float(d), 2),
        })

    sepakat = sum(1 for t in tetangga if t["kelompok"] == NAMA_KELAS[kode])
    return jsonify(
        kode=kode,
        kelompok=NAMA_KELAS[kode],
        deskripsi=DESKRIPSI[kode],
        tetangga=tetangga,
        sepakat=sepakat,
        k=meta["k"],
    )


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
