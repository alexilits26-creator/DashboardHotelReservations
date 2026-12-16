# Hotel CRM — Prediksi Pembatalan Reservasi & Segmentasi Tamu

Final Project Data Mining dan Visualisasi 2026 · Dataset: Hotel Reservations (Kaggle)

## Struktur folder
```
hotel_crm/
├── Hotel_CRM_Analysis.ipynb      # notebook analisis lengkap + output (preprocessing s.d. deployment)
├── app.py                        # dashboard Streamlit (6 halaman)
├── requirements.txt
├── data/
│   ├── Hotel Reservations.csv            # data mentah
│   ├── hotel_reservations_clean.xlsx     # dataset bersih (untuk dikumpulkan)
│   ├── dashboard_data.csv                # data + persona + probabilitas, dibaca dashboard
│   └── sample_upcoming_bookings.csv      # contoh/template untuk halaman Batch Scoring
├── models/
│   ├── cancel_model.joblib       # pipeline Random Forest (model terbaik)
│   ├── cluster_model.joblib      # scaler + K-Means + nama persona
│   └── metadata.json             # metrik, kurva ROC, feature importance, dll.
└── figures/                      # 14 grafik PNG dari notebook untuk artikel/PPT
```

## Menjalankan
```bash
pip install -r requirements.txt
jupyter notebook Hotel_CRM_Analysis.ipynb   # opsional: melatih ulang & membuat ulang artefak
streamlit run app.py
```
Notebook harus dijalankan dari folder ini, karena memakai path relatif `data/`, `models/`, dan `figures/`.

## Deploy ke Streamlit Community Cloud
1. Upload seluruh folder ini ke repositori GitHub (publik). File `models/cancel_model.joblib` berukuran sekitar 46 MB, masih di bawah batas GitHub 100 MB, jadi tidak perlu Git LFS.
2. Di share.streamlit.io pilih **Create app**, lalu arahkan ke repositori, branch, dan file `app.py`.
3. Di **Advanced settings**, pilih **Python 3.12 atau 3.13** (pandas 3 membutuhkan Python ≥ 3.11).
4. Salin link aplikasi ke file `.txt` dan ke PPT sesuai ketentuan.

Jika notebook dijalankan ulang dengan versi scikit-learn lain, perbarui versi di `requirements.txt` agar sama, karena file model `.joblib` hanya dapat dibaca oleh versi yang sama.
