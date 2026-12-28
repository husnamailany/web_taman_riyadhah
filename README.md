# Klasifikasi Kepuasan Pengunjung Taman Riyadhah (Naive Bayes)

## Menjalankan
Nyalakan MySQL dulu (XAMPP: tombol Start pada MySQL). Database `taman_riyadhah` dibuat otomatis.
Jika user/password berbeda, atur variabel DB_USER dan DB_PASSWORD.

    pip install -r requirements.txt
    python app.py
Buka http://127.0.0.1:5000

## Data
    python app.py ekspor hasil.csv      # unduh semua jawaban
    python app.py impor googleform.csv  # kolom: usia,gender,frekuensi,x1..x8,y,saran
Jalankan impor sekali saja per file agar data tidak ganda.

## Metode
CategoricalNB (alpha=1). Kelas: y 1-2 Tidak Puas, 3 Cukup, 4-5 Puas.
Evaluasi: stratified k-fold (maksimal 5). Model aktif mulai 100 responden.

## Online (Vercel + TiDB Cloud)
Isi Environment Variables di Vercel: DB_HOST, DB_PORT=4000, DB_USER, DB_PASSWORD, DB_NAME=taman_riyadhah, DB_SSL=1
