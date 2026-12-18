"""Melatih model KNN dari data/zoo.csv dan menyimpannya ke folder model/.

Jalankan manual dengan:  python train_model.py
Alurnya sama dengan notebook TA-10: split 80:20 (stratify, random_state=42),
StandardScaler di-fit hanya pada data latih, lalu KNN dengan K=3.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
DATA = BASE / "data" / "zoo.csv"
MODEL_DIR = BASE / "model"

K = 3

FEATURES = [
    "hair", "feathers", "eggs", "milk", "airborne", "aquatic", "predator",
    "toothed", "backbone", "breathes", "venomous", "fins", "legs", "tail",
    "domestic", "catsize",
]

NAMA_KELAS = {
    1: "Mamalia", 2: "Burung", 3: "Reptil", 4: "Ikan",
    5: "Amfibi", 6: "Serangga", 7: "Invertebrata lain",
}


def train(save=True):
    df = pd.read_csv(DATA)
    X, y = df[FEATURES], df["class_type"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler().fit(X_train)
    knn = KNeighborsClassifier(n_neighbors=K).fit(scaler.transform(X_train), y_train)

    meta = {
        "fitur": FEATURES,
        "kelas": NAMA_KELAS,
        "k": K,
        "n_total": int(len(df)),
        "n_train": int(len(X_train)),
        "nama_latih": df.loc[X_train.index, "animal_name"].tolist(),
        "label_latih": y_train.astype(int).tolist(),
    }

    if save:
        try:
            MODEL_DIR.mkdir(exist_ok=True)
            joblib.dump(knn, MODEL_DIR / "knn_model.pkl")
            joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
            joblib.dump(meta, MODEL_DIR / "meta.pkl")
        except OSError:
            pass  # disk hanya-baca: model tetap dipakai dari memori
    return knn, scaler, meta


if __name__ == "__main__":
    train(save=True)
    print("Model tersimpan di folder model/")
