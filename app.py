"""Klasifikasi kepuasan pengunjung Taman Riyadhah dengan Categorical Naive Bayes."""
import csv, os, ssl, sys
from contextlib import closing
import pymysql
from flask import Flask, render_template, request
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import CategoricalNB

app = Flask(__name__)
# Nilai bawaan cocok untuk XAMPP (user root tanpa password)
DB_CONFIG = dict(host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "3306")),
                 user=os.getenv("DB_USER", "root"), password=os.getenv("DB_PASSWORD", ""))
DB_NAME = os.getenv("DB_NAME", "taman_riyadhah")
if os.getenv("DB_SSL") == "1":   # wajib untuk database online seperti TiDB Cloud
    DB_CONFIG["ssl"] = ssl.create_default_context()
MIN_DATA = 100
ITEMS = ["Kebersihan taman terjaga", "Tempat sampah mencukupi", "Saya merasa aman di taman",
         "Penataan taman rapi dan enak dipandang", "Tempat duduk mencukupi",
         "Pepohonan membuat taman teduh", "Suasana taman tenang, tidak terganggu kebisingan",
         "Parkir di tepi jalan mudah dan aman digunakan"]
KEYS = [f"x{i}" for i in range(1, 9)]
CLASSES = ["Tidak Puas", "Cukup", "Puas"]
CHOICES = {"usia": ["< 17", "17-25", "26-40", "> 40"], "gender": ["Laki-laki", "Perempuan"],
           "frekuensi": ["Baru sekali", "Beberapa kali sebulan", "Hampir setiap minggu"]}
COLS = [*CHOICES, *KEYS, "y", "saran"]

def db():
    return pymysql.connect(**DB_CONFIG, database=DB_NAME, charset="utf8mb4", autocommit=True)

def init_db():
    """Buat database dan tabel bila belum ada."""
    with closing(pymysql.connect(**DB_CONFIG, autocommit=True)) as con, con.cursor() as cur:
        try:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` CHARACTER SET utf8mb4")
        except pymysql.err.OperationalError:
            pass   # di hosting, database dibuat lewat panel
        cur.execute(f"USE `{DB_NAME}`")
        cur.execute("CREATE TABLE IF NOT EXISTS jawaban (id INT AUTO_INCREMENT PRIMARY KEY, "
                    "usia VARCHAR(10), gender VARCHAR(12), frekuensi VARCHAR(30), "
                    + ", ".join(f"{k} TINYINT NOT NULL" for k in [*KEYS, "y"])
                    + ", saran VARCHAR(500), waktu TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")

def query(sql, args=None):
    with closing(db()) as con, con.cursor() as cur:
        cur.execute(sql, args)
        return cur.fetchall()

def rows():
    return query(f"SELECT {','.join(KEYS)}, y FROM jawaban")

def save(data):
    query(f"INSERT INTO jawaban ({','.join(COLS)}) VALUES ({','.join(['%s'] * len(COLS))})",
          [data.get(c, "") for c in COLS])

def label(y):
    return 0 if y <= 2 else 1 if y == 3 else 2

def train(data):
    """Kembalikan (model, akurasi CV, akurasi tebakan mayoritas) atau None."""
    y = [label(r[8]) for r in data]
    if len(data) < MIN_DATA or len(set(y)) < 2:
        return None
    X = [[v - 1 for v in r[:8]] for r in data]
    model = CategoricalNB(alpha=1.0, min_categories=5)
    counts = [y.count(c) for c in set(y)]
    folds, acc = min(5, min(counts)), None
    if folds >= 2:
        cv = StratifiedKFold(folds, shuffle=True, random_state=42)
        acc = cross_val_score(model, X, y, cv=cv).mean()
    return model.fit(X, y), acc, max(counts) / len(y)

@app.before_request
def siapkan_database():
    if not app.config.get("SIAP"):   # di Vercel blok __main__ tidak dijalankan
        init_db()
        app.config["SIAP"] = True

@app.route("/")
def beranda():
    data = rows()
    trained = train(data)
    dist = [sum(label(r[8]) == c for r in data) for c in range(3)]
    avg = [round(sum(r[i] for r in data) / len(data), 2) if data else 0 for i in range(8)]
    return render_template("beranda.html", n=len(data), minimum=MIN_DATA, trained=trained,
                           dist=dist, avg=avg, items=ITEMS, classes=CLASSES)

@app.route("/kuesioner", methods=["GET", "POST"])
def kuesioner():
    page = dict(items=ITEMS, choices=CHOICES, form=request.form, error=None)
    if request.method == "GET":
        return render_template("kuesioner.html", **page)
    f = request.form
    valid = (all(f.get(k) in set("12345") for k in [*KEYS, "y"])
             and all(f.get(k) in v for k, v in CHOICES.items()))
    if not valid:
        page["error"] = "Masih ada pertanyaan yang belum dijawab."
        return render_template("kuesioner.html", **page), 400
    data = {c: f.get(c, "").strip()[:500] for c in COLS}
    for k in [*KEYS, "y"]:
        data[k] = int(data[k])
    trained, result = train(rows()), None   # dilatih sebelum jawaban ini disimpan
    if trained:
        model = trained[0]
        prob = model.predict_proba([[data[k] - 1 for k in KEYS]])[0]
        full = {CLASSES[c]: round(float(p) * 100, 1) for c, p in zip(model.classes_, prob)}
        result = (max(full, key=full.get), full)
    save(data)
    low = [ITEMS[i] for i, k in enumerate(KEYS) if data[k] <= 2]
    return render_template("hasil.html", result=result, low=low)

def command(action, path):
    if action == "ekspor":
        with open(path, "w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(COLS)
            w.writerows(query(f"SELECT {','.join(COLS)} FROM jawaban"))
    elif action == "impor":   # CSV (mis. dari Google Form) berkolom x1..x8 dan y
        with open(path, encoding="utf-8-sig") as src:
            data = list(csv.DictReader(src))
        for number, r in enumerate(data, 2):
            if any(r.get(k) not in set("12345") for k in [*KEYS, "y"]):
                sys.exit(f"Baris {number} tidak lengkap/salah. Tidak ada data diimpor.")
        for r in data:
            save({**r, **{k: int(r[k]) for k in [*KEYS, "y"]}})
        print(len(data), "data diimpor")

if __name__ == "__main__":
    init_db()
    if len(sys.argv) == 3:
        command(*sys.argv[1:])
    else:
        app.run()
