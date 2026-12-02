"""Streamlit-приложение для инференса цены автомобиля."""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pickle"
RAW_TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
)

# --- visual system (dark) ---
BG = "#0B1220"
PANEL = "#121A2A"
PAPER = "#121A2A"
INK = "#E8EEF4"
INK_SOFT = "#7DD3C7"
ACCENT = "#F59E0B"
ACCENT_DEEP = "#D97706"
TEAL = "#2DD4BF"
CORAL = "#FB7185"
MUTED = "#94A3B8"
GRID = "#243044"

st.set_page_config(
    page_title="Прогноз цены автомобиля",
    page_icon="▣",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Manrope:wght@400;500;600;700&display=swap');

:root {
  --bg: #0B1220;
  --panel: #121A2A;
  --text: #E8EEF4;
  --muted: #94A3B8;
  --accent: #F59E0B;
  --accent-deep: #D97706;
  --teal: #2DD4BF;
  --line: #243044;
}

html, body, [class*="css"] {
  font-family: 'Manrope', sans-serif;
  color: var(--text);
}

.stApp {
  background:
    radial-gradient(1000px 520px at 12% -8%, rgba(245, 158, 11, 0.12), transparent 55%),
    radial-gradient(900px 480px at 100% 0%, rgba(45, 212, 191, 0.10), transparent 50%),
    linear-gradient(165deg, #0B1220 0%, #0E1626 55%, #101A2C 100%);
  background-attachment: fixed;
  color: var(--text);
}

.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  opacity: 0.22;
  background-image:
    linear-gradient(rgba(232, 238, 244, 0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(232, 238, 244, 0.04) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: linear-gradient(to bottom, black 0%, transparent 88%);
  z-index: 0;
}

.block-container {
  padding-top: 1.2rem !important;
  padding-bottom: 3rem !important;
  max-width: 1180px;
}

[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { visibility: hidden; }

h1, h2, h3, p, label, span, div {
  color: var(--text);
}

.section-title {
  font-family: 'Syne', sans-serif;
  font-weight: 700;
  font-size: 1.35rem;
  letter-spacing: -0.02em;
  color: var(--text);
  margin: 0.2rem 0 0.35rem 0;
}

.section-sub {
  color: var(--muted);
  font-size: 0.95rem;
  margin-bottom: 1rem;
}

.stat-strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.85rem;
  margin: 0.4rem 0 1.2rem 0;
  animation: rise 0.8s ease-out 0.08s both;
}

.stat {
  padding: 0.95rem 1rem 0.85rem;
  border-left: 3px solid var(--accent);
  background: rgba(18, 26, 42, 0.88);
  border-top: 1px solid rgba(36, 48, 68, 0.9);
  border-right: 1px solid rgba(36, 48, 68, 0.9);
  border-bottom: 1px solid rgba(36, 48, 68, 0.9);
}

.stat .label {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin-bottom: 0.25rem;
}

.stat .value {
  font-family: 'Syne', sans-serif;
  font-weight: 700;
  font-size: 1.55rem;
  color: var(--text);
  letter-spacing: -0.03em;
}

.panel {
  padding: 1rem 1.1rem 0.4rem;
  margin-bottom: 0.9rem;
  background: rgba(18, 26, 42, 0.78);
  border: 1px solid rgba(36, 48, 68, 0.95);
  animation: rise 0.75s ease-out 0.12s both;
}

.panel-label {
  font-size: 0.75rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.65rem;
}

.price-banner {
  margin-top: 1rem;
  padding: 1.25rem 1.4rem;
  background: linear-gradient(115deg, #152033 0%, #1A2B40 70%);
  border-left: 4px solid var(--accent);
  animation: rise 0.55s ease-out both;
}

.price-banner .eyebrow {
  color: rgba(148, 163, 184, 0.95);
  font-size: 0.8rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin-bottom: 0.2rem;
}

.price-banner .amount {
  font-family: 'Syne', sans-serif;
  font-weight: 800;
  font-size: clamp(2rem, 4vw, 2.7rem);
  color: #F8FAFC;
  letter-spacing: -0.03em;
  line-height: 1;
}

.price-banner .hint {
  margin-top: 0.45rem;
  color: #FCD34D;
  font-size: 0.88rem;
}

.nav-row {
  margin: 0 0 1.25rem 0;
}

.stButton > button {
  font-family: 'Syne', sans-serif !important;
  font-weight: 700 !important;
  letter-spacing: -0.01em;
  border-radius: 6px !important;
  min-height: 3.4rem !important;
  font-size: 1.05rem !important;
  padding: 0.75rem 1.1rem !important;
  transition: transform 0.18s ease, background 0.18s ease, border-color 0.18s ease !important;
  border: 1px solid transparent !important;
}

button[kind="primary"],
.stButton > button[kind="primary"],
div[data-testid="stButton"] button[kind="primary"] {
  background: var(--accent) !important;
  color: #0B1220 !important;
}

button[kind="secondary"],
.stButton > button[kind="secondary"],
div[data-testid="stButton"] button[kind="secondary"] {
  background: rgba(18, 26, 42, 0.95) !important;
  color: var(--text) !important;
  border: 1px solid var(--line) !important;
}

.stButton > button:hover {
  background: var(--accent-deep) !important;
  transform: translateY(-1px);
  color: #fff !important;
  border-color: var(--accent-deep) !important;
}

[data-testid="stFileUploader"] {
  background: rgba(18, 26, 42, 0.85);
  border: 1px dashed rgba(148, 163, 184, 0.35);
  padding: 0.6rem;
}

div[data-testid="stRadio"] > label,
div[data-testid="stWidgetLabel"] p,
label {
  font-weight: 600;
  color: var(--text) !important;
}

[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
  color: var(--text) !important;
}

.stExpander, [data-testid="stExpander"] {
  background: rgba(18, 26, 42, 0.7);
  border: 1px solid var(--line);
}

@keyframes rise {
  from { opacity: 0; transform: translateY(12px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 768px) {
  .stat-strip { grid-template-columns: 1fr; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def style_ax(ax, title: str = "") -> None:
    ax.set_facecolor(PAPER)
    ax.figure.patch.set_facecolor(PAPER)
    ax.set_title(title, fontfamily="sans-serif", fontsize=12, color=INK, pad=10, loc="left", fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.55)
    ax.set_axisbelow(True)
    leg = ax.get_legend()
    if leg is not None:
        leg.get_frame().set_facecolor(PAPER)
        leg.get_frame().set_edgecolor(GRID)
        for text in leg.get_texts():
            text.set_color(MUTED)


def fig_canvas(w=5.6, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=140)
    style_ax(ax)
    return fig, ax


@st.cache_resource
def load_artifact():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def parse_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.extract(r"([-+]?\d*\.?\d+)", expand=False),
        errors="coerce",
    )


def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    s = str(value).strip().lower().replace(",", "")
    nums = re.findall(r"[-+]?\d*\.?\d+", s)
    if not nums:
        return np.nan, np.nan
    torque_val = float(nums[0])
    if "kgm" in s or "kg-m" in s:
        pos_nm, pos_kgm = s.find("nm"), s.find("kgm")
        if pos_nm == -1 or (pos_kgm != -1 and pos_kgm < pos_nm):
            torque_val *= 9.80665
    rpm = float(nums[-1]) if len(nums) >= 2 else np.nan
    return torque_val, rpm


def _needs_parse(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        return False
    return True


def prepare_raw(df: pd.DataFrame, medians: dict) -> pd.DataFrame:
    out = df.copy()

    # На Cloud pandas может дать string-dtype, не object — парсим всегда, если не число
    if _needs_parse(out["mileage"]):
        out["mileage"] = parse_number(out["mileage"])
    if _needs_parse(out["engine"]):
        out["engine"] = parse_number(out["engine"])
    if _needs_parse(out["max_power"]):
        out["max_power"] = parse_number(out["max_power"])

    if "max_torque_rpm" not in out.columns or _needs_parse(out["torque"]):
        if _needs_parse(out["torque"]):
            parsed = out["torque"].apply(parse_torque)
            out["torque"] = parsed.apply(lambda x: x[0])
            out["max_torque_rpm"] = parsed.apply(lambda x: x[1])
        elif "max_torque_rpm" not in out.columns:
            out["max_torque_rpm"] = np.nan

    out["mileage"] = pd.to_numeric(out["mileage"], errors="coerce")
    out["engine"] = pd.to_numeric(out["engine"], errors="coerce")
    out["max_power"] = pd.to_numeric(out["max_power"], errors="coerce")
    out["torque"] = pd.to_numeric(out["torque"], errors="coerce")
    out["max_torque_rpm"] = pd.to_numeric(out["max_torque_rpm"], errors="coerce")
    out["seats"] = pd.to_numeric(out["seats"], errors="coerce")

    for col, val in medians.items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(float(val))

    out["engine"] = out["engine"].astype(float).round().astype(int)
    out["seats"] = out["seats"].astype(float).round().astype(int)
    return out


@st.cache_data
def load_eda_data():
    """Скачивает train и сам делает ту же предобработку, что в ноутбуке. CSV не нужен."""
    df = pd.read_csv(RAW_TRAIN_URL)
    feature_cols = [c for c in df.columns if c != "selling_price"]
    df = df.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)
    art = load_artifact()
    return prepare_raw(df, art["medians"])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["brand"] = out["name"].astype(str).str.split().str[0]
    out["year2"] = out["year"] ** 2
    out["hp_per_liter"] = out["max_power"] / (out["engine"] / 1000.0)
    out["log_km"] = np.log1p(out["km_driven"])
    out["is_first_owner"] = (out["owner"] == "First Owner").astype(int)
    return out


def transform(df: pd.DataFrame, art: dict) -> np.ndarray:
    fe = add_features(df)
    num = fe[art["num_features"]].reset_index(drop=True)
    ohe = pd.DataFrame(
        art["ohe"].transform(fe[art["cat_features"]]),
        columns=art["ohe"].get_feature_names_out(art["cat_features"]),
    )
    X = pd.concat([num, ohe], axis=1)
    X = X.reindex(columns=art["feature_names"], fill_value=0)
    return art["scaler"].transform(X)


def predict(df: pd.DataFrame, art: dict) -> np.ndarray:
    Xs = transform(df, art)
    pred = art["model"].predict(Xs)
    if art.get("model_type") == "ridge_log":
        pred = np.expm1(pred)
    return pred


def fmt_price(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


inject_styles()

art = load_artifact()
eda = load_eda_data()

PAGES = {
    "eda": "Обзор рынка",
    "pred": "Оценить авто",
    "coef": "Веса модели",
}
if "page" not in st.session_state:
    st.session_state.page = "eda"

nav = st.columns(3, gap="small")
for col, (key, label) in zip(nav, PAGES.items()):
    with col:
        active = st.session_state.page == key
        if st.button(
            label,
            key=f"nav_{key}",
            use_container_width=True,
            type="primary" if active else "secondary",
        ):
            st.session_state.page = key
            st.rerun()

page = st.session_state.page

if page == "eda":
    st.markdown('<div class="section-title">Срез обучающей выборки</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Ключевые ориентиры по train-данным, на которых обучена модель.</div>',
        unsafe_allow_html=True,
    )

    n_obj = len(eda)
    mean_p = eda["selling_price"].mean() if "selling_price" in eda.columns else 0
    med_p = eda["selling_price"].median() if "selling_price" in eda.columns else 0
    st.markdown(
        f"""
<div class="stat-strip">
  <div class="stat"><div class="label">Объектов</div><div class="value">{n_obj:,}</div></div>
  <div class="stat"><div class="label">Средняя цена</div><div class="value">{fmt_price(mean_p)}</div></div>
  <div class="stat"><div class="label">Медиана</div><div class="value">{fmt_price(med_p)}</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        fig, ax = fig_canvas()
        if "selling_price" in eda.columns:
            vals = eda["selling_price"].clip(upper=eda["selling_price"].quantile(0.98))
            ax.hist(vals, bins=36, color="#1F6F78", edgecolor=PAPER, linewidth=0.4, alpha=0.92)
            ax.axvline(med_p, color=ACCENT, linewidth=2.0, linestyle="--", label="медиана")
            ax.legend(frameon=False, fontsize=9)
            ax.set_xlabel("Цена")
            ax.set_ylabel("Частота")
            style_ax(ax, "Распределение цен")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_b:
        fig, ax = fig_canvas()
        if {"year", "selling_price"}.issubset(eda.columns):
            sample = eda.sample(min(2500, len(eda)), random_state=42)
            ax.scatter(
                sample["year"],
                sample["selling_price"],
                s=12,
                alpha=0.28,
                c=TEAL,
                linewidths=0,
            )
            ax.set_xlabel("Год выпуска")
            ax.set_ylabel("Цена")
            style_ax(ax, "Цена и возраст автомобиля")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    col_c, col_d = st.columns(2, gap="large")
    with col_c:
        fig, ax = fig_canvas()
        if {"max_power", "selling_price"}.issubset(eda.columns):
            sample = eda.sample(min(2500, len(eda)), random_state=42)
            ax.scatter(
                sample["max_power"],
                sample["selling_price"],
                s=12,
                alpha=0.28,
                c=ACCENT_DEEP,
                linewidths=0,
            )
            ax.set_xlabel("Мощность, bhp")
            ax.set_ylabel("Цена")
            style_ax(ax, "Цена и мощность")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_d:
        fig, ax = fig_canvas()
        if {"fuel", "selling_price"}.issubset(eda.columns):
            order = eda.groupby("fuel")["selling_price"].median().sort_values(ascending=False).index.tolist()
            data = [eda.loc[eda["fuel"] == f, "selling_price"].values for f in order]
            bp = ax.boxplot(
                data,
                tick_labels=order,
                patch_artist=True,
                medianprops=dict(color=ACCENT, linewidth=2),
                whiskerprops=dict(color=INK_SOFT),
                capprops=dict(color=INK_SOFT),
                flierprops=dict(marker="o", markersize=2.5, alpha=0.25, markerfacecolor=MUTED),
            )
            for i, box in enumerate(bp["boxes"]):
                box.set_facecolor("#134E4A" if i % 2 == 0 else "#1E3A5F")
                box.set_alpha(0.75)
                box.set_edgecolor("#94A3B8")
            ax.set_ylabel("Цена")
            style_ax(ax, "Цена по типу топлива")
            ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

elif page == "pred":
    st.markdown('<div class="section-title">Оценка стоимости</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Заполните карточку авто или загрузите CSV со списком объектов.</div>',
        unsafe_allow_html=True,
    )

    if hasattr(st, "segmented_control"):
        mode = st.segmented_control("Режим ввода", options=["Форма", "CSV-файл"], default="Форма")
        if mode is None:
            mode = "Форма"
    else:
        mode = st.radio("Режим ввода", ["Форма", "CSV-файл"], horizontal=True)

    if mode == "Форма":
        st.markdown('<div class="panel"><div class="panel-label">Параметры автомобиля</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        name = c1.text_input("Модель / name", "Maruti Swift Dzire VDI")
        year = c2.number_input("Год выпуска", 1990, 2025, 2015)
        km_driven = c3.number_input("Пробег, км", 0, 5_000_000, 50_000, step=1000)

        c1, c2, c3 = st.columns(3)
        fuel = c1.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
        seller_type = c2.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
        transmission = c3.selectbox("КПП", ["Manual", "Automatic"])

        c1, c2, c3 = st.columns(3)
        owner = c1.selectbox(
            "Владелец",
            ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
        )
        mileage = c2.number_input("Расход / mileage", 0.0, 60.0, 20.0)
        engine = c3.number_input("Объём двигателя, CC", 600, 5000, 1248)

        c1, c2, c3 = st.columns(3)
        max_power = c1.number_input("Мощность, bhp", 20.0, 500.0, 74.0)
        torque = c2.number_input("Крутящий момент, Nm", 1.0, 2000.0, 190.0)
        max_torque_rpm = c3.number_input("Обороты макс. момента", 500.0, 10000.0, 2000.0)
        seats = st.slider("Число мест", 2, 14, 5)
        st.markdown("</div>", unsafe_allow_html=True)

        row = pd.DataFrame(
            [
                {
                    "name": name,
                    "year": year,
                    "km_driven": km_driven,
                    "fuel": fuel,
                    "seller_type": seller_type,
                    "transmission": transmission,
                    "owner": owner,
                    "mileage": mileage,
                    "engine": engine,
                    "max_power": max_power,
                    "torque": torque,
                    "max_torque_rpm": max_torque_rpm,
                    "seats": seats,
                }
            ]
        )

        go = st.button("Рассчитать стоимость", type="primary", use_container_width=True, key="predict_btn")
        if go:
            pred = float(predict(row, art)[0])
            med = float(eda["selling_price"].median()) if "selling_price" in eda.columns else pred
            delta = (pred - med) / med * 100 if med else 0
            side = "выше медианы рынка" if delta >= 0 else "ниже медианы рынка"
            st.markdown(
                f"""
<div class="price-banner">
  <div class="eyebrow">Прогноз цены</div>
  <div class="amount">{fmt_price(pred)}</div>
  <div class="hint">{abs(delta):.1f}% {side} · train median {fmt_price(med)}</div>
</div>
""",
                unsafe_allow_html=True,
            )
    else:
        st.markdown('<div class="panel"><div class="panel-label">Пакетная оценка</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Загрузите CSV", type=["csv"])
        st.caption(
            "Колонки: name, year, km_driven, fuel, seller_type, transmission, "
            "owner, mileage, engine, max_power, torque, seats (+ опционально max_torque_rpm)."
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded is not None:
            raw = pd.read_csv(uploaded)
            prepared = prepare_raw(raw, art["medians"])
            preds = predict(prepared, art)
            out = raw.copy()
            out["predicted_price"] = np.round(preds, 0).astype(int)

            c1, c2, c3 = st.columns(3)
            c1.metric("Строк", len(out))
            c2.metric("Средний прогноз", fmt_price(out["predicted_price"].mean()))
            c3.metric("Медиана прогноза", fmt_price(out["predicted_price"].median()))

            st.dataframe(out.head(50), use_container_width=True, hide_index=True)
            st.download_button(
                "Скачать predictions.csv",
                out.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )

elif page == "coef":
    st.markdown('<div class="section-title">Интерпретация модели</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Топ коэффициентов Ridge в пространстве log-цены. Знак показывает направление влияния.</div>',
        unsafe_allow_html=True,
    )

    coefs = pd.Series(art["coefficients"], index=art["feature_names"])
    top_n = st.slider("Сколько весов показать", 10, 40, 20, 5)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(top_n)

    fig, ax = fig_canvas(w=8.5, h=max(4.5, top_n * 0.28))
    colors = [TEAL if v >= 0 else CORAL for v in top.values]
    y_pos = np.arange(len(top))
    ax.barh(y_pos, top.values[::-1], color=colors[::-1], height=0.72, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(top.index[::-1]), fontsize=8.5)
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_xlabel("Коэффициент")
    style_ax(ax, f"Топ-{top_n} весов")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    m1, m2 = st.columns(2)
    m1.markdown(
        f"<div class='stat'><div class='label'>Intercept</div><div class='value' style='font-size:1.2rem'>{art.get('intercept', 0):.4f}</div></div>",
        unsafe_allow_html=True,
    )
    m2.markdown(
        f"<div class='stat'><div class='label'>Тип модели</div><div class='value' style='font-size:1.2rem'>{art.get('model_type', 'ridge')}</div></div>",
        unsafe_allow_html=True,
    )

    with st.expander("Полная таблица коэффициентов"):
        table = (
            coefs.sort_values(key=np.abs, ascending=False)
            .rename("coef")
            .to_frame()
            .assign(abs_coef=lambda d: d["coef"].abs())
        )
        st.dataframe(table, use_container_width=True)
