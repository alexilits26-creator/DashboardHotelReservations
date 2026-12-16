"""
Hotel CRM Dashboard — Prediksi Pembatalan Reservasi & Segmentasi Tamu
Final Project Data Mining dan Visualisasi 2026

Jalankan:  streamlit run app.py
Membutuhkan artefak hasil notebook Hotel_CRM_Analysis.ipynb:
  models/cancel_model.joblib, models/cluster_model.joblib, models/metadata.json,
  data/dashboard_data.csv, data/sample_upcoming_bookings.csv
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

BASE = Path(__file__).parent
st.set_page_config(page_title="Hotel CRM Dashboard", page_icon="🏨", layout="wide")

# ----------------------------------------------------------------------------
# Konstanta tampilan
# ----------------------------------------------------------------------------
C_CANCEL, C_OK = "#E4572E", "#2E86AB"
STATUS_COLORS = {"Canceled": C_CANCEL, "Not_Canceled": C_OK}
RISK_COLORS = {"Rendah": "#2A9D8F", "Sedang": "#E9C46A", "Tinggi": "#E4572E"}
PERSONA_COLORS = {
    "Last-Minute & Corporate": "#2A9D8F",
    "Engaged Planner": "#2E86AB",
    "Premium Family": "#9B5DE5",
    "Uncommitted Early Booker": "#E4572E",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
LEAD_ORDER = ["0-7 hari", "8-30 hari", "31-90 hari", "91-180 hari", ">180 hari"]
RAW_COLUMNS = [
    "no_of_adults", "no_of_children", "no_of_weekend_nights", "no_of_week_nights", "type_of_meal_plan",
    "required_car_parking_space", "room_type_reserved", "lead_time", "arrival_year", "arrival_month",
    "arrival_date", "market_segment_type", "repeated_guest", "no_of_previous_cancellations",
    "no_of_previous_bookings_not_canceled", "avg_price_per_room", "no_of_special_requests",
]
FEATURE_LABELS = {
    "lead_time": "Lead time (hari sebelum kedatangan)",
    "avg_price_per_room": "Harga kamar per malam",
    "no_of_special_requests": "Jumlah special request",
    "market_segment_type": "Market segment",
    "arrival_month": "Bulan kedatangan",
    "arrival_date": "Tanggal kedatangan",
    "arrival_weekday": "Hari kedatangan",
    "total_nights": "Total malam",
    "total_guests": "Total tamu",
    "no_of_week_nights": "Malam hari kerja",
    "no_of_weekend_nights": "Malam akhir pekan",
    "weekend_ratio": "Porsi malam akhir pekan",
    "no_of_adults": "Jumlah dewasa",
    "no_of_children": "Jumlah anak",
    "repeated_guest": "Tamu berulang",
    "no_of_previous_cancellations": "Riwayat pembatalan",
    "no_of_previous_bookings_not_canceled": "Riwayat menginap (tidak batal)",
    "required_car_parking_space": "Butuh parkir",
    "type_of_meal_plan": "Paket makan",
    "room_type_reserved": "Tipe kamar",
}
ACTIONS = {
    "Tinggi": [
        "Minta deposit atau tawarkan tarif non-refundable dengan diskon kecil",
        "Kirim email/WA konfirmasi pada H-14 dan H-3",
        "Masukkan ke perhitungan kuota overbooking",
    ],
    "Sedang": [
        "Kirim pengingat kedatangan dan tawarkan add-on (sarapan, transfer bandara)",
        "Ajak tamu mengisi preferensi kamar / special request",
        "Pantau jika ada perubahan tanggal",
    ],
    "Rendah": [
        "Kirim email sambutan dan ucapan terima kasih",
        "Tawarkan pendaftaran program loyalitas",
        "Tawarkan upgrade berbayar saat check-in",
    ],
}


def fmt_eur(x):
    return f"€{x:,.0f}"


def fmt_k(x):
    if abs(x) >= 1e6:
        return f"€{x/1e6:,.2f} jt"
    if abs(x) >= 1e3:
        return f"€{x/1e3:,.1f} rb"
    return f"€{x:,.0f}"


# ----------------------------------------------------------------------------
# Memuat model & data
# ----------------------------------------------------------------------------
@st.cache_resource
def load_models():
    model = joblib.load(BASE / "models" / "cancel_model.joblib")
    cluster = joblib.load(BASE / "models" / "cluster_model.joblib")
    with open(BASE / "models" / "metadata.json") as f:
        meta = json.load(f)
    return model, cluster, meta


@st.cache_data
def load_data():
    d = pd.read_csv(BASE / "data" / "dashboard_data.csv", parse_dates=["arrival_dt"])
    d["status"] = np.where(d.is_canceled == 1, "Canceled", "Not_Canceled")
    d["year_month"] = d.arrival_dt.dt.to_period("M").astype(str)
    return d


@st.cache_data
def load_sample():
    return pd.read_csv(BASE / "data" / "sample_upcoming_bookings.csv")


model, cluster_bundle, META = load_models()
DATA = load_data()
FEATURES = META["features"]
CAT_FEATURES = META["cat_features"]
RISK_BINS, RISK_LABELS = META["risk_bins"], META["risk_labels"]


# ----------------------------------------------------------------------------
# Fungsi inti (sama dengan notebook)
# ----------------------------------------------------------------------------
def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["arrival_dt"] = pd.to_datetime(
        dict(year=d.arrival_year, month=d.arrival_month, day=d.arrival_date), errors="coerce"
    )
    d["total_nights"] = d.no_of_weekend_nights + d.no_of_week_nights
    d["total_guests"] = d.no_of_adults + d.no_of_children
    d["arrival_weekday"] = d.arrival_dt.dt.dayofweek
    d["weekend_ratio"] = d.no_of_weekend_nights / d.total_nights.replace(0, np.nan)
    d["est_revenue"] = d.avg_price_per_room * d.total_nights
    d["lead_time_group"] = pd.cut(d.lead_time, [-1, 7, 30, 90, 180, 10_000], labels=LEAD_ORDER).astype(str)
    return d


def validate(d: pd.DataFrame) -> pd.Series:
    """Mengembalikan alasan baris tidak valid (string kosong = valid)."""
    reason = pd.Series("", index=d.index)
    reason[d.arrival_dt.isna()] += "tanggal tidak valid; "
    reason[d.total_nights <= 0] += "total malam = 0; "
    reason[d.no_of_adults <= 0] += "tidak ada tamu dewasa; "
    return reason.str.rstrip("; ")


def assign_persona(d: pd.DataFrame) -> pd.Series:
    b = cluster_bundle
    Z = d[b["features"]].astype(float).copy()
    Z[b["log_features"]] = np.log1p(Z[b["log_features"]])
    labels = b["kmeans"].predict(b["scaler"].transform(Z))
    return pd.Series(labels, index=d.index).map(b["names"])


def predict_proba(d: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(d[FEATURES])[:, 1]


def risk_tier(p):
    return pd.cut(pd.Series(p), RISK_BINS, labels=RISK_LABELS, right=False).astype(str).values


@st.cache_data
def background_sample(n=150):
    return DATA[FEATURES].sample(n, random_state=7).reset_index(drop=True)


def explain_single(row: pd.DataFrame, top=6) -> pd.DataFrame:
    """Kontribusi tiap fitur = p(booking) − rata-rata p jika nilai fitur itu diganti nilai dari sampel data acak.
    Positif: nilai fitur pada booking ini membuat risiko lebih tinggi dibanding umumnya."""
    bg = background_sample()
    base_p = predict_proba(row)[0]
    rows = []
    for f in FEATURES:
        r = pd.concat([row] * len(bg), ignore_index=True)
        r[f] = bg[f].values
        rows.append(r)
    alt = predict_proba(pd.concat(rows, ignore_index=True)).reshape(len(FEATURES), len(bg)).mean(axis=1)

    def show(v):
        return f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, (float, np.floating)) else str(v)

    out = pd.DataFrame({
        "feature": FEATURES,
        "Faktor": [FEATURE_LABELS.get(f, f) for f in FEATURES],
        "Nilai booking": [show(row.iloc[0][f]) for f in FEATURES],
        "Kontribusi": base_p - alt,
    })
    out = out[out["Kontribusi"].abs() > 0.005]
    return out.reindex(out["Kontribusi"].abs().sort_values(ascending=False).index).head(top)


# ----------------------------------------------------------------------------
# Sidebar: navigasi & filter
# ----------------------------------------------------------------------------
PAGES = [
    "📊 Executive Overview",
    "👥 Customer Segmentation",
    "🔍 Cancellation Insights",
    "🎯 Booking Risk Checker",
    "📋 Batch Scoring & Action List",
    "🧪 Model Performance",
]
with st.sidebar:
    st.title("🏨 Hotel CRM")
    st.caption("Prediksi pembatalan & segmentasi tamu")
    page = st.radio("Halaman", PAGES, label_visibility="collapsed")

    if page in PAGES[:3]:
        st.divider()
        st.subheader("Filter data")
        periods = sorted(DATA.year_month.unique())
        p_from, p_to = st.select_slider("Periode kedatangan", options=periods, value=(periods[0], periods[-1]))
        segs = sorted(DATA.market_segment_type.unique())
        sel_seg = st.multiselect("Market segment", segs, default=segs)
        rooms = sorted(DATA.room_type_reserved.unique())
        sel_room = st.multiselect("Tipe kamar", rooms, default=rooms)
        mask = (
            DATA.year_month.between(p_from, p_to)
            & DATA.market_segment_type.isin(sel_seg)
            & DATA.room_type_reserved.isin(sel_room)
        )
        D = DATA[mask]
        st.caption(f"{len(D):,} dari {len(DATA):,} reservasi")
    else:
        D = DATA
    st.divider()
    st.caption(f"Model: **{META['best_model']}** · K-Means k=4\n\nData: Hotel Reservations (Kaggle), Jul 2017 – Des 2018")

if D.empty:
    st.warning("Tidak ada data untuk filter yang dipilih. Ubah filter di sidebar.")
    st.stop()


# ----------------------------------------------------------------------------
# Halaman 1 — Executive Overview
# ----------------------------------------------------------------------------
def page_overview():
    st.title("📊 Executive Overview")
    st.caption("Gambaran besar performa reservasi dan dampak pembatalan terhadap pendapatan.")

    n = len(D)
    cancel_rate = D.is_canceled.mean()
    rev_real = D.loc[D.is_canceled == 0, "est_revenue"].sum()
    rev_lost = D.loc[D.is_canceled == 1, "est_revenue"].sum()
    adr = D.loc[D.avg_price_per_room > 0, "avg_price_per_room"].mean()

    c = st.columns(6)
    c[0].metric("Total reservasi", f"{n:,}", border=True)
    c[1].metric("Cancel rate", f"{cancel_rate:.1%}", border=True)
    c[2].metric("Pendapatan masuk", fmt_k(rev_real), border=True,
                help="Estimasi pendapatan kamar (harga × jumlah malam) dari reservasi yang tidak batal")
    c[3].metric(f"Hilang ({rev_lost/(rev_real+rev_lost):.0%})", fmt_k(rev_lost), border=True,
                help="Estimasi pendapatan kamar dari reservasi yang dibatalkan, dan porsinya dari total potensi")
    c[4].metric("ADR", f"€{adr:,.1f}", border=True, help="Average Daily Rate: rata-rata harga kamar per malam")
    c[5].metric("Lead time", f"{D.lead_time.mean():,.0f} hari", border=True, help="Rata-rata lead time")

    m = D.groupby("year_month").agg(
        canceled=("is_canceled", "sum"), total=("is_canceled", "size"), rate=("is_canceled", "mean"),
        rev_real=("est_revenue", lambda s: s[D.loc[s.index, "is_canceled"] == 0].sum()),
        rev_lost=("est_revenue", lambda s: s[D.loc[s.index, "is_canceled"] == 1].sum()),
    ).reset_index()
    m["not_canceled"] = m.total - m.canceled

    left, right = st.columns(2)
    with left:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=m.year_month, y=m.not_canceled, name="Not canceled", marker_color=C_OK)
        fig.add_bar(x=m.year_month, y=m.canceled, name="Canceled", marker_color=C_CANCEL)
        fig.add_scatter(x=m.year_month, y=m.rate * 100, name="Cancel rate (%)", mode="lines+markers",
                        line=dict(color="#264653", width=2), secondary_y=True)
        fig.update_layout(barmode="stack", title="Reservasi & cancel rate per bulan kedatangan",
                          legend=dict(orientation="h", y=-0.25), height=420, margin=dict(t=50))
        fig.update_yaxes(title_text="Jumlah reservasi", secondary_y=False)
        fig.update_yaxes(title_text="Cancel rate (%)", secondary_y=True, showgrid=False,
                         range=[0, max(m.rate.max() * 115, 5)])
        st.plotly_chart(fig)
    with right:
        fig = go.Figure()
        fig.add_bar(x=m.year_month, y=m.rev_real, name="Terealisasi", marker_color=C_OK)
        fig.add_bar(x=m.year_month, y=m.rev_lost, name="Hilang (batal)", marker_color=C_CANCEL)
        fig.update_layout(barmode="stack", title="Estimasi pendapatan kamar per bulan (€)", height=420,
                          legend=dict(orientation="h", y=-0.25), margin=dict(t=50))
        st.plotly_chart(fig)

    left, mid, right = st.columns(3)
    with left:
        s = D.groupby("market_segment_type").agg(n=("is_canceled", "size"), rate=("is_canceled", "mean")).reset_index()
        fig = px.pie(s, names="market_segment_type", values="n", hole=0.55, title="Komposisi market segment")
        fig.update_layout(height=360, margin=dict(t=50), legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig)
    with mid:
        s = s.sort_values("rate")
        fig = px.bar(s, x="rate", y="market_segment_type", orientation="h", text=s.rate.map("{:.0%}".format),
                     title="Cancel rate per market segment", color_discrete_sequence=[C_CANCEL])
        fig.update_layout(height=360, xaxis_tickformat=".0%", xaxis_title="", yaxis_title="", margin=dict(t=50))
        st.plotly_chart(fig)
    with right:
        r = D.groupby("room_type_reserved").agg(n=("is_canceled", "size"), adr=("avg_price_per_room", "mean"),
                                                rate=("is_canceled", "mean")).reset_index()
        fig = px.scatter(r, x="adr", y="rate", size="n", text="room_type_reserved", size_max=50,
                         title="Tipe kamar: harga vs cancel rate",
                         color_discrete_sequence=[C_OK])
        fig.update_traces(textposition="top center", textfont_size=10)
        fig.update_layout(height=360, yaxis_tickformat=".0%", xaxis_title="Rata-rata harga (€)",
                          yaxis_title="Cancel rate", margin=dict(t=50))
        st.plotly_chart(fig)

    worst = m.loc[m.rate.idxmax()]
    top_seg = s.sort_values("rate", ascending=False).iloc[0]
    st.info(
        f"**Ringkasan:** dari {n:,} reservasi, **{cancel_rate:.1%} dibatalkan** dan menghilangkan sekitar "
        f"**{fmt_k(rev_lost)}** potensi pendapatan kamar. Bulan dengan cancel rate tertinggi adalah "
        f"**{worst.year_month} ({worst.rate:.0%})**, dan segmen paling rawan batal adalah "
        f"**{top_seg.market_segment_type} ({top_seg.rate:.0%})**."
    )


# ----------------------------------------------------------------------------
# Halaman 2 — Customer Segmentation
# ----------------------------------------------------------------------------
def page_segmentation():
    st.title("👥 Customer Segmentation")
    st.caption("Persona tamu hasil K-Means (k=4) berdasarkan lead time, harga kamar, lama menginap, jumlah tamu, "
               "dan special request. Status pembatalan tidak dipakai saat membentuk cluster.")

    prof = D.groupby("persona").agg(
        n=("is_canceled", "size"), cancel_rate=("is_canceled", "mean"), revenue=("est_revenue", "sum"),
        lead_time=("lead_time", "mean"), price=("avg_price_per_room", "mean"), nights=("total_nights", "mean"),
        guests=("total_guests", "mean"), special_req=("no_of_special_requests", "mean"),
        children=("no_of_children", "mean"), repeated=("repeated_guest", "mean"),
        online=("market_segment_type", lambda s: (s == "Online").mean()),
    )
    prof["share"] = prof.n / prof.n.sum()
    prof["rev_share"] = prof.revenue / prof.revenue.sum()
    prof["lost"] = D[D.is_canceled == 1].groupby("persona").est_revenue.sum().reindex(prof.index).fillna(0)
    prof = prof.sort_values("cancel_rate")
    info = META["persona_info"]

    cols = st.columns(len(prof))
    for col, (name, r) in zip(cols, prof.iterrows()):
        with col.container(border=True):
            st.markdown(f"<h4 style='color:{PERSONA_COLORS.get(name, '#333')};margin-bottom:0'>{name}</h4>",
                        unsafe_allow_html=True)
            st.caption(info.get(name, {}).get("desc", ""))
            stats = [("Reservasi", f"{r.n:,.0f} ({r.share:.0%})"), ("Cancel rate", f"{r.cancel_rate:.1%}"),
                     ("Porsi pendapatan", f"{r.rev_share:.0%}"), ("Pendapatan hilang", fmt_k(r.lost))]
            st.markdown(
                "<table style='width:100%;border:none;font-size:0.95rem'>" + "".join(
                    f"<tr><td style='border:none;padding:2px 0;color:#666'>{k}</td>"
                    f"<td style='border:none;padding:2px 0;text-align:right;font-weight:600'>{v}</td></tr>"
                    for k, v in stats) + "</table>", unsafe_allow_html=True)
            st.markdown(f"**Strategi CRM:** {info.get(name, {}).get('strategy', '')}")

    left, right = st.columns([1.1, 1])
    with left:
        radar_cols = {"lead_time": "Lead time", "price": "Harga", "nights": "Lama menginap",
                      "guests": "Jumlah tamu", "special_req": "Special request", "online": "Porsi online"}
        norm = prof[list(radar_cols)].copy()
        norm = (norm - norm.min()) / (norm.max() - norm.min()).replace(0, 1)
        fig = go.Figure()
        for name, r in norm.iterrows():
            vals = list(r.values) + [r.values[0]]
            fig.add_trace(go.Scatterpolar(r=vals, theta=list(radar_cols.values()) + [list(radar_cols.values())[0]],
                                          name=name, fill="toself", opacity=0.45,
                                          line=dict(color=PERSONA_COLORS.get(name))))
        fig.update_layout(title="Profil persona (dinormalisasi 0–1 antarpersona)", height=460,
                          polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                          legend=dict(orientation="h", y=-0.15), margin=dict(t=60))
        st.plotly_chart(fig)
    with right:
        samp = D.sample(min(4000, len(D)), random_state=1)
        fig = px.scatter(samp, x="lead_time", y="avg_price_per_room", color="persona", opacity=0.5,
                         color_discrete_map=PERSONA_COLORS, title="Sebaran reservasi: lead time vs harga (sampel)",
                         labels={"lead_time": "Lead time (hari)", "avg_price_per_room": "Harga/malam (€)"})
        fig.update_traces(marker=dict(size=5))
        fig.update_layout(height=460, legend=dict(orientation="h", y=-0.2), margin=dict(t=60))
        st.plotly_chart(fig)

    left, right = st.columns(2)
    with left:
        ct = pd.crosstab(D.persona, D.market_segment_type, normalize="index")
        fig = px.imshow(ct, text_auto=".0%", color_continuous_scale="Blues", aspect="auto",
                        title="Komposisi market segment per persona")
        fig.update_layout(height=360, xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig)
    with right:
        long = prof.reset_index()[["persona", "share", "rev_share", "cancel_rate"]].melt(id_vars="persona")
        long["variable"] = long.variable.map({"share": "Porsi reservasi", "rev_share": "Porsi pendapatan",
                                              "cancel_rate": "Cancel rate"})
        fig = px.bar(long, x="value", y="persona", color="variable", barmode="group", orientation="h",
                     text=long.value.map("{:.0%}".format), title="Ukuran, nilai, dan risiko tiap persona",
                     color_discrete_sequence=["#8ab6d6", C_OK, C_CANCEL])
        fig.update_layout(height=360, xaxis_tickformat=".0%", xaxis_title="", yaxis_title="",
                          legend=dict(orientation="h", y=-0.2, title=""))
        st.plotly_chart(fig)

    with st.expander("Tabel profil lengkap per persona"):
        show = prof.rename(columns={
            "n": "Reservasi", "cancel_rate": "Cancel rate", "revenue": "Potensi pendapatan (€)",
            "lead_time": "Lead time", "price": "Harga (€)", "nights": "Malam", "guests": "Tamu",
            "special_req": "Special req", "children": "Anak", "repeated": "Tamu berulang", "online": "Online",
            "share": "Porsi reservasi", "rev_share": "Porsi pendapatan", "lost": "Pendapatan hilang (€)"})
        st.dataframe(show.style.format({
            "Reservasi": "{:,.0f}", "Cancel rate": "{:.1%}", "Potensi pendapatan (€)": "{:,.0f}",
            "Lead time": "{:.1f}", "Harga (€)": "{:.1f}", "Malam": "{:.2f}", "Tamu": "{:.2f}",
            "Special req": "{:.2f}", "Anak": "{:.2f}", "Tamu berulang": "{:.1%}", "Online": "{:.0%}",
            "Porsi reservasi": "{:.1%}", "Porsi pendapatan": "{:.1%}", "Pendapatan hilang (€)": "{:,.0f}"}))


# ----------------------------------------------------------------------------
# Halaman 3 — Cancellation Insights
# ----------------------------------------------------------------------------
def rate_bar(d, col, title, order=None, label_map=None):
    r = d.groupby(col).agg(rate=("is_canceled", "mean"), n=("is_canceled", "size")).reset_index()
    r[col] = r[col].astype(str)
    if label_map:
        r[col] = r[col].map(lambda v: label_map.get(v, v))
    if order:
        r[col] = pd.Categorical(r[col], [o for o in order if o in set(r[col])], ordered=True)
        r = r.sort_values(col)
    fig = px.bar(r, x=col, y="rate", text=[f"{a:.0%}<br>n={b:,}" for a, b in zip(r.rate, r.n)], title=title,
                 color_discrete_sequence=[C_CANCEL])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(type="category")
    fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_title="Cancel rate", xaxis_title="",
                      yaxis_range=[0, max(r.rate.max() * 1.3, 0.05)], margin=dict(t=50))
    return fig


def page_insights():
    st.title("🔍 Cancellation Insights")
    st.caption("Faktor-faktor yang membedakan reservasi batal dan tidak batal.")

    c1, c2 = st.columns(2)
    c1.plotly_chart(rate_bar(D, "lead_time_group", "Cancel rate per kelompok lead time", order=LEAD_ORDER))
    sr = D.assign(sr=D.no_of_special_requests.clip(upper=3).astype(str).replace({"3": "3+"}))
    c2.plotly_chart(rate_bar(sr, "sr", "Cancel rate per jumlah special request", order=["0", "1", "2", "3+"]))

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(D, x="lead_time", color="status", nbins=60, barmode="overlay", opacity=0.6,
                           histnorm="probability density", color_discrete_map=STATUS_COLORS,
                           title="Distribusi lead time: batal vs tidak batal")
        fig.update_layout(height=380, xaxis_title="Lead time (hari)", yaxis_title="Kepadatan",
                          legend=dict(orientation="h", y=-0.2, title=""))
        st.plotly_chart(fig)
    with c2:
        fig = px.box(D[D.avg_price_per_room > 0], x="status", y="avg_price_per_room", color="status",
                     color_discrete_map=STATUS_COLORS, title="Harga kamar per status", points=False)
        fig.update_layout(height=380, showlegend=False, xaxis_title="", yaxis_title="Harga/malam (€)")
        st.plotly_chart(fig)

    st.subheader("Eksplorasi faktor lain")
    options = {
        "Bulan kedatangan": ("arrival_month", [str(i) for i in range(1, 13)], dict(zip(map(str, range(1, 13)), MONTHS))),
        "Market segment": ("market_segment_type", None, None),
        "Paket makan": ("type_of_meal_plan", None, None),
        "Tipe kamar": ("room_type_reserved", None, None),
        "Total malam (dibatasi 7+)": ("nights_cap", [str(i) for i in range(1, 7)] + ["7+"], None),
        "Total tamu": ("total_guests", None, None),
        "Tamu berulang": ("repeated_guest", None, {"0": "Tamu baru", "1": "Tamu berulang"}),
        "Butuh parkir": ("required_car_parking_space", None, {"0": "Tidak", "1": "Ya"}),
        "Hari kedatangan": ("arrival_weekday", None,
                            dict(zip(map(str, range(7)), ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]))),
    }
    choice = st.selectbox("Pilih faktor", list(options))
    col, order, lmap = options[choice]
    dd = D.assign(nights_cap=D.total_nights.clip(upper=7).astype(str).replace({"7": "7+"}))
    if order and lmap:
        order = [lmap.get(o, o) for o in order]
    st.plotly_chart(rate_bar(dd, col, f"Cancel rate per {choice.lower()}", order=order, label_map=lmap))

    c1, c2 = st.columns([1.2, 1])
    with c1:
        hm = D.pivot_table(index="lead_time_group", columns="arrival_month", values="is_canceled", aggfunc="mean")
        hm = hm.reindex([o for o in LEAD_ORDER if o in hm.index])
        hm.columns = [MONTHS[c - 1] for c in hm.columns]
        fig = px.imshow(hm, text_auto=".0%", color_continuous_scale="OrRd", aspect="auto",
                        title="Cancel rate: lead time × bulan kedatangan")
        fig.update_layout(height=380, xaxis_title="", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig)
    with c2:
        imp = pd.Series(META["permutation_importance"]).sort_values()
        imp = imp[imp > 0.001]
        fig = px.bar(x=imp.values, y=[FEATURE_LABELS.get(i, i) for i in imp.index], orientation="h",
                     title=f"Faktor terpenting menurut model ({META['best_model']})",
                     color_discrete_sequence=[C_OK])
        fig.update_layout(height=380, xaxis_title="Penurunan F1 jika fitur diacak", yaxis_title="")
        st.plotly_chart(fig)

    lt = D.groupby("lead_time_group").is_canceled.mean()
    st.info(
        "**Insight:** cancel rate naik dari "
        f"**{lt.get('0-7 hari', np.nan):.0%}** untuk reservasi ≤7 hari menjadi **{lt.get('>180 hari', np.nan):.0%}** "
        "untuk reservasi >180 hari. Tamu yang mengajukan special request jauh lebih jarang membatalkan, "
        "dan tamu berulang hampir tidak pernah batal, sehingga program loyalitas dan ajakan mengisi preferensi "
        "kamar adalah strategi yang menjanjikan."
    )


# ----------------------------------------------------------------------------
# Halaman 4 — Booking Risk Checker
# ----------------------------------------------------------------------------
def gauge(p, tier):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 44}},
        title={"text": f"Risiko pembatalan: <b>{tier}</b>"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#264653"},
               "steps": [{"range": [0, RISK_BINS[1] * 100], "color": RISK_COLORS["Rendah"]},
                         {"range": [RISK_BINS[1] * 100, RISK_BINS[2] * 100], "color": RISK_COLORS["Sedang"]},
                         {"range": [RISK_BINS[2] * 100, 100], "color": RISK_COLORS["Tinggi"]}]}))
    fig.update_layout(height=300, margin=dict(t=60, b=10, l=30, r=30))
    return fig


def page_risk_checker():
    st.title("🎯 Booking Risk Checker")
    st.caption("Masukkan detail satu reservasi untuk melihat peluang batal, persona tamu, dan tindakan yang disarankan.")

    with st.form("booking"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Tamu**")
            adults = st.number_input("Jumlah dewasa", 1, 4, 2)
            children = st.number_input("Jumlah anak", 0, 5, 0)
            repeated = st.selectbox("Tamu berulang?", ["Tidak", "Ya"]) == "Ya"
            prev_ok = st.number_input("Riwayat menginap (tidak batal)", 0, 60, 0)
            prev_cancel = st.number_input("Riwayat pembatalan", 0, 15, 0)
        with c2:
            st.markdown("**Menginap**")
            arrival = st.date_input("Tanggal kedatangan", value=pd.Timestamp("2018-08-15"))
            weekend = st.number_input("Malam akhir pekan", 0, 7, 1)
            week = st.number_input("Malam hari kerja", 0, 17, 2)
            lead = st.slider("Lead time (hari sebelum kedatangan)", 0, 450, 90)
            special = st.number_input("Jumlah special request", 0, 5, 0)
        with c3:
            st.markdown("**Pemesanan**")
            segment = st.selectbox("Market segment", ["Online", "Offline", "Corporate", "Aviation", "Complementary"])
            room = st.selectbox("Tipe kamar", [f"Room_Type {i}" for i in range(1, 8)])
            meal = st.selectbox("Paket makan", ["Meal Plan 1", "Meal Plan 2", "Meal Plan 3", "Not Selected"])
            price = st.number_input("Harga kamar per malam (€)", 0.0, 600.0, 110.0, step=5.0)
            parking = st.selectbox("Butuh parkir?", ["Tidak", "Ya"]) == "Ya"
        submitted = st.form_submit_button("Hitung risiko", type="primary")

    if not submitted:
        st.info("Isi form lalu tekan **Hitung risiko**.")
        return
    if weekend + week == 0:
        st.error("Total malam tidak boleh 0.")
        return

    raw = pd.DataFrame([{
        "no_of_adults": adults, "no_of_children": children, "no_of_weekend_nights": weekend,
        "no_of_week_nights": week, "type_of_meal_plan": meal, "required_car_parking_space": int(parking),
        "room_type_reserved": room, "lead_time": lead, "arrival_year": arrival.year,
        "arrival_month": arrival.month, "arrival_date": arrival.day, "market_segment_type": segment,
        "repeated_guest": int(repeated), "no_of_previous_cancellations": prev_cancel,
        "no_of_previous_bookings_not_canceled": prev_ok, "avg_price_per_room": price,
        "no_of_special_requests": special,
    }])
    row = add_features(raw)
    p = float(predict_proba(row)[0])
    tier = risk_tier([p])[0]
    persona = assign_persona(row).iloc[0]
    revenue = float(row.est_revenue.iloc[0])

    c1, c2, c3 = st.columns([1.1, 1, 1])
    with c1:
        st.plotly_chart(gauge(p, tier))
    with c2:
        with st.container(border=True):
            st.markdown("**Persona tamu**")
            st.markdown(f"<h3 style='color:{PERSONA_COLORS.get(persona)};margin-top:0'>{persona}</h3>",
                        unsafe_allow_html=True)
            st.caption(META["persona_info"][persona]["desc"])
        a, b = st.columns(2)
        a.metric("Nilai reservasi", fmt_eur(revenue), border=True)
        b.metric("Pendapatan berisiko", fmt_eur(revenue * p), border=True, help="Nilai reservasi × probabilitas batal")
    with c3:
        with st.container(border=True):
            st.markdown(f"**Tindakan yang disarankan (risiko {tier})**")
            for a in ACTIONS[tier]:
                st.markdown(f"- {a}")
            st.markdown(f"**Strategi persona:** {META['persona_info'][persona]['strategy']}")

    st.subheader("Mengapa model memberi skor ini?")
    ex = explain_single(row[FEATURES])
    if ex.empty:
        st.write("Tidak ada faktor yang menonjol; reservasi ini mirip dengan reservasi tipikal.")
        return
    ex["Arah"] = np.where(ex.Kontribusi > 0, "Menaikkan risiko", "Menurunkan risiko")
    st.write(f"Peluang batal booking ini **{p:.0%}**, dibanding rata-rata **{DATA.is_canceled.mean():.0%}** di data historis.")
    fig = px.bar(ex.iloc[::-1], x="Kontribusi", y="Faktor", orientation="h", color="Arah",
                 color_discrete_map={"Menaikkan risiko": C_CANCEL, "Menurunkan risiko": "#2A9D8F"},
                 text=ex.iloc[::-1].Kontribusi.map(lambda v: f"{v:+.0%}"))
    fig.update_layout(height=320, xaxis_tickformat="+.0%", yaxis_title="", legend_title="",
                      xaxis_title="Kontribusi terhadap peluang batal")
    st.plotly_chart(fig)
    st.caption("Cara membaca: batang merah berarti nilai faktor tersebut pada booking ini membuat peluang batal lebih "
               "tinggi dibanding jika faktor itu bernilai seperti reservasi lain pada umumnya (faktor lain tetap); "
               "batang hijau berarti sebaliknya. Satuan: poin persentase.")
    st.dataframe(ex[["Faktor", "Nilai booking", "Kontribusi"]].assign(
        Kontribusi=lambda x: x.Kontribusi.map(lambda v: f"{v:+.1%}")).astype(str), hide_index=True)


# ----------------------------------------------------------------------------
# Halaman 5 — Batch Scoring & Action List
# ----------------------------------------------------------------------------
def to_excel(sheets: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, d in sheets.items():
            d.to_excel(w, sheet_name=name, index=False)
    return buf.getvalue()


def page_batch():
    st.title("📋 Batch Scoring & Action List")
    st.caption("Unggah daftar reservasi mendatang (CSV) untuk diberi skor risiko, dikelompokkan ke persona, "
               "dan diprioritaskan untuk tindak lanjut tim CRM.")

    sample = load_sample()
    c1, c2 = st.columns([2, 1])
    with c1:
        up = st.file_uploader("Unggah CSV reservasi", type=["csv"])
    with c2:
        st.download_button("⬇️ Unduh template / contoh CSV", sample.to_csv(index=False).encode(),
                           "sample_upcoming_bookings.csv", "text/csv")
        use_sample = st.toggle("Pakai data contoh (300 reservasi)", value=up is None)

    if up is not None and not use_sample:
        try:
            src = pd.read_csv(up)
        except Exception as e:
            st.error(f"File tidak dapat dibaca: {e}")
            return
    elif use_sample:
        src = sample.copy()
    else:
        st.info("Unggah file CSV atau aktifkan data contoh.")
        return

    missing = [c for c in RAW_COLUMNS if c not in src.columns]
    if missing:
        st.error("Kolom berikut tidak ada di file: " + ", ".join(missing))
        st.caption("Gunakan template di atas sebagai acuan format kolom.")
        return

    d = add_features(src)
    d["Catatan"] = validate(d)
    bad = d[d.Catatan != ""]
    d = d[d.Catatan == ""].copy()
    if not bad.empty:
        st.warning(f"{len(bad)} baris dilewati karena data tidak valid (lihat tabel di bagian bawah).")
    if d.empty:
        st.error("Tidak ada baris valid untuk diproses.")
        return

    d["cancel_proba"] = predict_proba(d)
    d["risk"] = risk_tier(d.cancel_proba)
    d["persona"] = assign_persona(d)
    d["revenue_at_risk"] = d.est_revenue * d.cancel_proba
    d["action"] = d.risk.map(lambda t: ACTIONS[t][0])
    if "Booking_ID" not in d.columns:
        d["Booking_ID"] = [f"ROW{i+1:05d}" for i in range(len(d))]

    k = st.columns(5)
    k[0].metric("Reservasi diproses", f"{len(d):,}", border=True)
    k[1].metric("Risiko tinggi", f"{(d.risk == 'Tinggi').sum():,}", f"{(d.risk == 'Tinggi').mean():.0%}",
                delta_color="off", border=True)
    k[2].metric("Perkiraan jumlah batal", f"{d.cancel_proba.sum():,.0f}", help="Jumlah probabilitas batal", border=True)
    k[3].metric("Total nilai reservasi", fmt_k(d.est_revenue.sum()), border=True)
    k[4].metric("Pendapatan berisiko", fmt_k(d.revenue_at_risk.sum()),
                f"{d.revenue_at_risk.sum()/d.est_revenue.sum():.0%} dari nilai", delta_color="off", border=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        rc = d.risk.value_counts().reindex(RISK_LABELS).fillna(0).reset_index()
        rc.columns = ["risk", "n"]
        fig = px.pie(rc, names="risk", values="n", hole=0.55, color="risk", color_discrete_map=RISK_COLORS,
                     title="Sebaran tingkat risiko", category_orders={"risk": RISK_LABELS})
        fig.update_traces(sort=False)
        fig.update_layout(height=330, margin=dict(t=50))
        st.plotly_chart(fig)
    with c2:
        pr = d.groupby("persona").revenue_at_risk.sum().sort_values().reset_index()
        fig = px.bar(pr, x="revenue_at_risk", y="persona", orientation="h", color="persona",
                     color_discrete_map=PERSONA_COLORS, title="Pendapatan berisiko per persona (€)")
        fig.update_layout(height=330, showlegend=False, xaxis_title="", yaxis_title="", margin=dict(t=50))
        st.plotly_chart(fig)
    with c3:
        fig = px.histogram(d, x="cancel_proba", color="risk", color_discrete_map=RISK_COLORS,
                           title="Distribusi probabilitas batal", category_orders={"risk": RISK_LABELS})
        fig.update_traces(xbins=dict(start=0, end=1, size=0.05))
        fig.update_layout(height=330, xaxis_title="Probabilitas", yaxis_title="Jumlah", xaxis_tickformat=".0%",
                          legend_title="", margin=dict(t=50))
        st.plotly_chart(fig)

    st.subheader("Daftar tindak lanjut")
    f1, f2, f3 = st.columns([1, 1, 1])
    tiers = f1.multiselect("Tingkat risiko", RISK_LABELS, default=["Tinggi", "Sedang"])
    personas = f2.multiselect("Persona", sorted(d.persona.unique()), default=sorted(d.persona.unique()))
    sort_by = f3.selectbox("Urutkan berdasarkan", ["Pendapatan berisiko", "Probabilitas batal", "Tanggal kedatangan"])
    sort_col = {"Pendapatan berisiko": "revenue_at_risk", "Probabilitas batal": "cancel_proba",
                "Tanggal kedatangan": "arrival_dt"}[sort_by]
    view = d[d.risk.isin(tiers) & d.persona.isin(personas)].sort_values(sort_col, ascending=sort_col == "arrival_dt")
    table = pd.DataFrame({
        "Booking_ID": view.Booking_ID, "Kedatangan": view.arrival_dt.dt.date, "Lead time": view.lead_time,
        "Segment": view.market_segment_type, "Malam": view.total_nights, "Nilai (€)": view.est_revenue.round(0),
        "Prob. batal": view.cancel_proba, "Risiko": view.risk, "Persona": view.persona,
        "Pendapatan berisiko (€)": view.revenue_at_risk.round(0), "Tindakan utama": view.action,
    })
    if "booking_status" in view.columns:
        table["Status aktual"] = view.booking_status
    st.dataframe(table, hide_index=True, height=380, column_config={
        "Prob. batal": st.column_config.ProgressColumn("Prob. batal", format="percent", min_value=0, max_value=1),
        "Nilai (€)": st.column_config.NumberColumn(format="€%d"),
        "Pendapatan berisiko (€)": st.column_config.NumberColumn(format="€%d"),
    })

    st.subheader("Rekomendasi overbooking per bulan")
    safety = st.slider("Faktor keamanan (porsi perkiraan pembatalan yang boleh di-overbook)", 0.3, 1.0, 0.6, 0.05,
                       help="Semakin kecil, semakin konservatif (risiko tamu tidak mendapat kamar lebih kecil).")
    ob = d.groupby(d.arrival_dt.dt.to_period("M").astype(str)).agg(
        reservasi=("cancel_proba", "size"), perkiraan_batal=("cancel_proba", "sum"),
        pendapatan_berisiko=("revenue_at_risk", "sum")).reset_index().rename(columns={"arrival_dt": "Bulan"})
    ob["saran_overbooking"] = np.floor(ob.perkiraan_batal * safety).astype(int)
    fig = go.Figure()
    fig.add_bar(x=ob.Bulan, y=ob.perkiraan_batal, name="Perkiraan batal", marker_color=C_CANCEL, opacity=0.6)
    fig.add_bar(x=ob.Bulan, y=ob.saran_overbooking, name="Saran kamar overbooking", marker_color="#264653")
    fig.update_layout(barmode="group", height=340, legend=dict(orientation="h", y=-0.25), margin=dict(t=20))
    st.plotly_chart(fig)
    st.caption("Saran overbooking = ⌊perkiraan jumlah batal × faktor keamanan⌋, dihitung dari jumlah "
               "probabilitas batal tiap reservasi pada bulan tersebut.")

    export = d.drop(columns=["arrival_dt", "Catatan"]).copy()
    export["actions_detail"] = export.risk.map(lambda t: " | ".join(ACTIONS[t]))
    xls = to_excel({
        "action_list": export.sort_values("revenue_at_risk", ascending=False),
        "overbooking": ob,
        "invalid_rows": bad.drop(columns=["arrival_dt"]) if not bad.empty else pd.DataFrame({"Catatan": []}),
    })
    st.download_button("⬇️ Unduh hasil scoring (Excel)", xls, "hotel_crm_action_list.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")

    if "booking_status" in d.columns:
        actual = (d.booking_status == "Canceled").astype(int)
        acc = ((d.cancel_proba >= 0.5).astype(int) == actual).mean()
        st.caption(f"File berisi kolom status aktual: akurasi prediksi pada file ini = {acc:.1%}.")
    if not bad.empty:
        with st.expander(f"Baris tidak valid ({len(bad)})"):
            st.dataframe(bad[[c for c in ["Booking_ID"] + RAW_COLUMNS[:12] if c in bad.columns] + ["Catatan"]],
                         hide_index=True)


# ----------------------------------------------------------------------------
# Halaman 6 — Model Performance
# ----------------------------------------------------------------------------
def page_model():
    st.title("🧪 Model Performance")
    st.caption(f"Data bersih {META['n_clean']:,} reservasi (dari {META['n_raw']:,}); split stratified 80:20 → "
               f"latih {META['n_train']:,}, uji {META['n_test']:,}.")

    tab1, tab2, tab3 = st.tabs(["Klasifikasi", "Clustering", "Feature selection"])
    with tab1:
        res = pd.DataFrame(META["test_results"]).set_index("Model")
        best = META["best_model"]
        k = st.columns(5)
        for col, m in zip(k, ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]):
            col.metric(f"{m} ({best})", f"{res.loc[best, m]:.3f}", border=True)

        c1, c2 = st.columns([1.2, 1])
        with c1:
            long = res.reset_index().melt(id_vars="Model", var_name="Metrik", value_name="Nilai")
            fig = px.bar(long, x="Metrik", y="Nilai", color="Model", barmode="group", text_auto=".3f",
                         title="Perbandingan model pada data uji",
                         color_discrete_sequence=["#8ab6d6", C_OK, "#264653"])
            fig.update_layout(height=400, yaxis_range=[0.5, 1], legend=dict(orientation="h", y=-0.2), yaxis_title="")
            st.plotly_chart(fig)
        with c2:
            fig = go.Figure()
            for name, r in META["roc_curves"].items():
                fig.add_scatter(x=r["fpr"], y=r["tpr"], mode="lines",
                                name=f"{name} (AUC {res.loc[name, 'ROC-AUC']:.3f})")
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), showlegend=False)
            fig.update_layout(title="Kurva ROC", height=400, xaxis_title="False Positive Rate",
                              yaxis_title="True Positive Rate", legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig)

        c1, c2 = st.columns([1, 1.2])
        with c1:
            sel = st.selectbox("Confusion matrix untuk model", list(META["confusion_matrices"]),
                               index=list(META["confusion_matrices"]).index(best))
            cm = np.array(META["confusion_matrices"][sel])
            fig = px.imshow(cm, text_auto=",", color_continuous_scale="Blues",
                            x=["Pred: Not_Canceled", "Pred: Canceled"], y=["Aktual: Not_Canceled", "Aktual: Canceled"])
            fig.update_layout(height=340, coloraxis_showscale=False, margin=dict(t=20))
            st.plotly_chart(fig)
        with c2:
            st.markdown("**Validasi silang 5-fold (data latih, parameter awal)**")
            st.dataframe(pd.DataFrame(META["cv_results"]).set_index("Model").style.format("{:.4f}"))
            st.markdown("**Hyperparameter terbaik (RandomizedSearchCV)**")
            st.dataframe(pd.DataFrame({k: [json.dumps(v)] for k, v in META["best_params"].items()}).T
                         .rename(columns={0: "Parameter"}))
            st.markdown("**Kalibrasi tingkat risiko pada data uji**")
            rt = pd.DataFrame(META["risk_table"])
            rt.columns = ["Risiko", "Jumlah", "Cancel aktual", "Porsi"]
            st.dataframe(rt.style.format({"Cancel aktual": "{:.1%}", "Porsi": "{:.1%}"}), hide_index=True)

        coef = pd.Series(META["lr_coefficients"])
        coef = coef.reindex(coef.abs().sort_values(ascending=False).index)[:12].sort_values()
        fig = px.bar(x=coef.values, y=coef.index, orientation="h",
                     color=np.where(coef.values > 0, "Menaikkan peluang batal", "Menurunkan peluang batal"),
                     color_discrete_map={"Menaikkan peluang batal": C_CANCEL, "Menurunkan peluang batal": "#2A9D8F"},
                     title="Koefisien Logistic Regression (fitur terstandardisasi)")
        fig.update_layout(height=420, xaxis_title="Koefisien", yaxis_title="", legend_title="")
        st.plotly_chart(fig)

    with tab2:
        cm_ = META["cluster_metrics"]
        k = st.columns(3)
        k[0].metric("Silhouette score", f"{cm_['silhouette']:.3f}", border=True)
        k[1].metric("Davies-Bouldin index", f"{cm_['davies_bouldin']:.3f}", border=True)
        k[2].metric("Calinski-Harabasz index", f"{cm_['calinski_harabasz']:,.0f}", border=True)
        ks = pd.DataFrame(META["cluster_k_search"])
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Elbow method (inertia)", "Silhouette score"))
        fig.add_scatter(x=ks.k, y=ks.inertia, mode="lines+markers", row=1, col=1, showlegend=False)
        fig.add_scatter(x=ks.k, y=ks.silhouette, mode="lines+markers", row=1, col=2, showlegend=False,
                        line=dict(color=C_CANCEL))
        for c in (1, 2):
            fig.add_vline(x=4, line_dash="dash", line_color="grey", row=1, col=c)
        fig.update_layout(height=360)
        st.plotly_chart(fig)
        st.markdown("Fitur clustering: lead time (log), harga kamar, total malam (log), total tamu, dan jumlah "
                    "special request, distandardisasi. **k = 4** dipilih dari elbow dan kemudahan interpretasi bisnis.")
        b = cluster_bundle
        cent = pd.DataFrame(b["kmeans"].cluster_centers_, columns=b["features"]).rename(index=b["names"])
        fig = px.imshow(cent, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-2, zmax=2, aspect="auto",
                        title="Centroid persona (z-score)")
        fig.update_layout(height=320)
        st.plotly_chart(fig)

    with tab3:
        mi = pd.Series(META["mutual_information"]).sort_values()
        kept = set(META["features"])
        fig = px.bar(x=mi.values, y=mi.index, orientation="h",
                     color=["Dipakai" if i in kept else "Dibuang" for i in mi.index],
                     color_discrete_map={"Dipakai": C_OK, "Dibuang": "#BBBBBB"},
                     title="Mutual Information tiap fitur terhadap status pembatalan")
        fig.update_layout(height=560, xaxis_title="Mutual Information", yaxis_title="", legend_title="")
        st.plotly_chart(fig)
        st.markdown(f"**Fitur yang dipakai model ({len(META['features'])}):** " + ", ".join(META["features"]))
        st.markdown("**Fitur yang dibuang:** " + ", ".join(META["dropped_features"]))


{
    PAGES[0]: page_overview,
    PAGES[1]: page_segmentation,
    PAGES[2]: page_insights,
    PAGES[3]: page_risk_checker,
    PAGES[4]: page_batch,
    PAGES[5]: page_model,
}[page]()
