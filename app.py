"""IRAQ DUSTGUARD AI - Streamlit front end.  Run: streamlit run app.py"""
import json

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from src import config as C
from src.features import clean
from src.predict import load_model, predict

st.set_page_config(page_title="IRAQ DUSTGUARD AI", page_icon="🌪️", layout="centered")

st.markdown("""
<style>
.stApp {background: linear-gradient(180deg,#0B3D2E 0%,#11604a 55%,#0B3D2E 100%); direction: rtl;}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li {color:#FFFFFF; text-align:right;}
.card {background:rgba(255,255,255,.12); border-radius:24px; padding:20px 24px; margin:10px 0;
       border:1px solid rgba(209,250,229,.25);}
.card * {color:#FFFFFF;}
.big {font-size:64px; font-weight:300; line-height:1.1;}
.pill {display:inline-block; background:#D1FAE5; border-radius:999px; padding:4px 16px; font-weight:700;}
.card .pill {color:#0B3D2E;}
.grid {display:grid; grid-template-columns:repeat(3,1fr); gap:10px;}
.cell {background:rgba(16,185,129,.22); border-radius:16px; padding:12px; text-align:center;}
.notice {background:#D1FAE5; color:#0B3D2E; border-radius:16px; padding:12px 18px; font-weight:700;}
[data-testid="stForm"] {background:rgba(255,255,255,.08); border-radius:24px;}
[data-testid="stFormSubmitButton"] button {background:#10B981; border:0; border-radius:999px;}
[data-baseweb="select"] *, [data-baseweb="input"] input {color:#0B3D2E !important;}
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"] {background:#FFFFFF !important;}
</style>
""", unsafe_allow_html=True)

LABELS = {"Date": "التاريخ", "Governorate": "المحافظة", "Temperature_C": "الحرارة (°م)",
          "Humidity_Pct": "الرطوبة (%)", "Wind_Speed_kmh": "الرياح (كم/س)",
          "Pressure_hPa": "الضغط (hPa)", "NDVI_Index": "الغطاء النباتي NDVI",
          "PM10_ug_m3": "PM10 (µg/m³)"}


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    records = pd.concat([pd.read_csv(C.TRAIN_CSV), pd.read_csv(C.TEST_CSV)], ignore_index=True)
    records = clean(records).sort_values(["Date", "Record_ID"])
    geo = pd.read_csv(C.GEO_PATH)
    holdout = pd.read_csv(C.HOLDOUT_PATH, parse_dates=["Date"])
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    importance = pd.read_csv(C.IMPORTANCE_PATH)
    return records, geo, holdout, metrics, importance


def fmt(value):
    return "غير متوفر" if value is None or pd.isna(value) else f"{value:g}"


def result_card(result, title):
    verdict = "عاصفة / موجة غبار" if result["class"] else "جو مستقر"
    st.markdown(f"""<div class="card"><div>{title}</div>
    <div class="big">{result['probability']:.0%}</div>
    <div>احتمالية الغبار حسب النموذج</div>
    <p><span class="pill">الصنف: {verdict}</span> <span class="pill">الخطورة: {result['risk']}</span></p></div>""",
                unsafe_allow_html=True)
    if result["imputed"]:
        names = "، ".join(LABELS[f] for f in result["imputed"])
        st.warning(f"قيم مفقودة عُوّضت داخل النموذج: {names}. الثقة بالنتيجة أقل.")


def factors_card(result):
    rows = ""
    for f in result["factors"]:
        value = f["value"]
        shown = value if isinstance(value, str) else fmt(value)
        arrow = "▲" if f["effect"] > 0 else "▼"
        rows += (f"<div>{arrow} <b>{LABELS[f['feature']]}</b>: {shown} — {f['direction']} "
                 f"({abs(f['effect']) * 100:.1f} نقطة مئوية)</div>")
    st.markdown(f"""<div class="card"><b>أهم العوامل لهذا التوقع</b>{rows or '<div>لا يوجد عامل منفرد يغيّر النتيجة.</div>'}
    <div style="opacity:.75;font-size:13px">التأثير = الفرق في الاحتمالية عند استبدال القيمة بوسيط بيانات التدريب.</div></div>""",
                unsafe_allow_html=True)


model = get_model()
records, geo, holdout, metrics, importance = get_data()
names_ar = dict(zip(geo.Governorate, geo.name_ar))

st.title("🌪️ IRAQ DUSTGUARD AI")
st.markdown('<div class="notice">⚠️ البيانات تاريخية من ملف المسابقة، وليست طقساً مباشراً. '
            'التطبيق لا يستخدم GPS ولا أي مصدر طقس حي.</div>', unsafe_allow_html=True)

gov = st.selectbox("اختر المحافظة", sorted(records.Governorate.dropna().unique()),
                   format_func=lambda g: names_ar.get(g, g))
latest = records[records.Governorate == gov].iloc[-1]
current = predict(latest.to_dict(), model)

result_card(current, f"{names_ar.get(gov, gov)} — آخر سجل متوفر بتاريخ {latest.Date}")
cells = "".join(f'<div class="cell"><div>{LABELS[c]}</div><h3>{fmt(latest[c])}</h3></div>' for c in C.NUMERIC)
st.markdown(f'<div class="card"><div class="grid">{cells}</div></div>', unsafe_allow_html=True)
factors_card(current)

# ---- Map ----
st.subheader("خريطة الخطورة (من آخر سجل لكل محافظة)")
colors = dict(zip([label for _, label in C.RISK_LEVELS],
                  [[209, 250, 229], [250, 204, 21], [249, 115, 22], [220, 38, 38]]))
points = []
for _, g in geo.iterrows():
    subset = records[records.Governorate == g.Governorate]
    if subset.empty:
        continue
    row = subset.iloc[-1]
    r = predict(row.to_dict(), model)
    points.append({"lat": g.lat, "lon": g.lon, "name": g.name_ar, "date": row.Date,
                   "p": f"{r['probability']:.0%}", "risk": r["risk"], "color": colors[r["risk"]]})
st.pydeck_chart(pdk.Deck(
    map_style=None,
    initial_view_state=pdk.ViewState(latitude=float(geo.lat.mean()), longitude=float(geo.lon.mean()), zoom=4.8),
    layers=[pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_fill_color="color",
                      get_radius=38000, pickable=True)],
    tooltip={"text": "{name}\n{date}\n{p} - {risk}"}))
st.markdown("".join(f"<div>● {p['name']}: {p['p']} ({p['risk']}) — {p['date']}</div>" for p in points),
            unsafe_allow_html=True)
st.caption("إحداثيات مراكز المحافظات مرجع جغرافي تقريبي (geo/governorates.csv). خلفية الخريطة تحتاج إنترنت.")

# ---- Holdout chart ----
split = metrics["split"]["holdout"]
st.subheader("التوقعات مقابل الفعلي على فترة الاختبار")
st.caption(f"من {split['start']} إلى {split['end']} — للمحافظة المختارة. النموذج لم يتدرب على هذه الفترة.")
part = holdout[holdout.Governorate == gov]
base = alt.Chart(part).encode(x=alt.X("Date:T", title="التاريخ"))
line = base.mark_line(color="#10B981").encode(y=alt.Y("probability:Q", title="الاحتمالية / الفعلي"))
dots = base.mark_circle(size=70, color="#FFFFFF").encode(y="actual:Q", tooltip=["Date:T", "actual", "probability"])
st.altair_chart((line + dots).properties(height=300), width="stretch")
st.caption("الخط: الاحتمالية المتوقعة. النقاط: الحالة الفعلية (1 = غبار، 0 = مستقر).")

# ---- Manual input ----
st.subheader("إدخال يدوي للقيم الجوية")
with st.form("manual"):
    date = st.date_input("التاريخ", value=pd.to_datetime(latest.Date))
    values = {}
    columns = st.columns(2)
    for i, col in enumerate(C.NUMERIC):
        lo, hi = C.VALID_RANGES[col]
        default = latest[col] if pd.notna(latest[col]) else model["reference"][col]
        values[col] = columns[i % 2].number_input(
            LABELS[col], min_value=float(lo), max_value=float(hi) if hi != float("inf") else None,
            value=float(default), format="%.3f" if col == "NDVI_Index" else "%.1f", key=f"{gov}-{col}")
    submitted = st.form_submit_button("احسب التوقع")
if submitted:
    manual = predict({"Date": str(date), "Governorate": gov, **values}, model)
    result_card(manual, "نتيجة الإدخال اليدوي")
    factors_card(manual)

# ---- About ----
with st.expander("عن النموذج", expanded=True):
    chosen = metrics["selected_model"]
    st.markdown(f"**النموذج المختار:** {chosen} — تقسيم زمني عند {metrics['split']['cutoff']}: "
                f"تدريب {metrics['split']['train']['rows']} سجل، اختبار {split['rows']} سجل.")
    table = {name: m["holdout"] for name, m in metrics["models"].items()}
    table[f"RandomForest بدون PM10"] = metrics["ablation_without_pm10"]["holdout"]
    keys = ["accuracy", "f1", "precision", "recall", "roc_auc", "pr_auc"]
    st.dataframe(pd.DataFrame({n: {k: round(v[k], 3) for k in keys} for n, v in table.items()}))
    st.markdown("**الأهمية العامة للخصائص (permutation importance على الاختبار)**")
    st.dataframe(importance.round(4), hide_index=True)
    st.markdown("""**القيود:**
- PM10 وحده يكاد يحدد الهدف، وهو قياس متزامن: النموذج يصنّف حالة السجل ولا يتنبأ مسبقاً بأيام قادمة.
- لا GPS ولا طقس مباشر.
- البيانات تغطي خمس محافظات فقط.""")
