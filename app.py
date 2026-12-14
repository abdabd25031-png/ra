"""IRAQ DUSTGUARD AI - Streamlit front end.  Run: streamlit run app.py"""
import json
import sys

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from src import config as C
from src.features import clean
from src.predict import load_model, predict

POSITRON = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"

LABELS = {"Date": C.TIME_FEATURES_LABEL, "Governorate": "المحافظة", "Temperature_C": "الحرارة",
          "Humidity_Pct": "الرطوبة", "Wind_Speed_kmh": "الرياح", "Pressure_hPa": "الضغط",
          "NDVI_Index": "الغطاء النباتي", "PM10_ug_m3": "الجسيمات PM10"}
UNITS = {"Temperature_C": "°م", "Humidity_Pct": "%", "Wind_Speed_kmh": "كم/س", "Pressure_hPa": "hPa",
         "NDVI_Index": "NDVI", "PM10_ug_m3": "µg/m³"}
ICONS = {"Temperature_C": "🌡️", "Humidity_Pct": "💧", "Wind_Speed_kmh": "💨", "Pressure_hPa": "🧭",
         "NDVI_Index": "🌿", "PM10_ug_m3": "🌫️"}
RISK_COLORS = dict(zip([label for _, label in C.RISK_LEVELS],
                       ["#34D399", "#FACC15", "#F97316", "#DC2626"]))

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@200;300;400;600;700&display=swap');
html, body {direction: rtl;}
html, body, .stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li, .stApp div,
.stApp button, .stApp input, .stApp table, [data-baseweb="popover"] *, .deck-tooltip {
  font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif;}
.stApp {background: linear-gradient(180deg, #0B3D2E 0%, #10B981 100%); background-attachment: fixed;
  direction: rtl; text-align: right; color: #FFFFFF;}
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stAppDeployButton"]
  {display: none !important;}
[data-testid="stMainBlockContainer"] {max-width: 900px; margin: 0 auto; padding-top: 2rem;}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li {text-align: right;}
.glass, [data-testid="stForm"], [data-testid="stExpander"] details {
  background: rgba(255,255,255,0.12); backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
  border: 1px solid rgba(255,255,255,0.25); border-radius: 24px;}
.glass {padding: 18px 22px; margin: 6px 0;}
.hero {text-align: center;}
.hero .gov {font-size: 40px; font-weight: 600; line-height: 1.3;}
.hero .when {color: #D1FAE5; font-size: 14px;}
.hero .prob {font-size: 96px; font-weight: 200; line-height: 1.15;}
.hero .line {font-size: 20px; font-weight: 600;}
.grid {display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 6px 0;}
.cell {padding: 14px 16px; margin: 0; min-height: 128px;}
.cell .name {color: #D1FAE5; font-size: 13px;}
.cell .value {font-size: 34px; font-weight: 300; line-height: 1.3;}
.cell .unit {font-size: 14px; color: #D1FAE5;}
.cell .missing {font-size: 18px; font-weight: 600; margin-top: 4px;}
.cell .fill {font-size: 13px; color: #FFFFFF;}
.bar {position: relative; height: 12px; border-radius: 999px; margin: 14px 0 8px;}
.tick {position: absolute; top: 0; width: 2px; height: 12px; background: rgba(11,61,46,.75);}
.marker {position: absolute; top: -5px; width: 22px; height: 22px; margin-right: -11px; border-radius: 50%;
  background: #FFFFFF; border: 4px solid #0B3D2E; box-sizing: border-box;}
.scale {display: flex; font-size: 12px; color: #D1FAE5; text-align: center;}
.factor {display: flex; justify-content: space-between; gap: 10px; padding: 8px 0;
  border-bottom: 1px solid rgba(255,255,255,.15);}
.muted {color: #D1FAE5; font-size: 13px;}
.notice {background: #D1FAE5; color: #0B3D2E; border-radius: 16px; padding: 10px 18px; font-weight: 700;}
.legend {display: flex; gap: 18px; flex-wrap: wrap; justify-content: center;}
.dot {display: inline-block; width: 13px; height: 13px; border-radius: 50%; margin-left: 6px;
  border: 1px solid #FFFFFF;}
.tbl-wrap {overflow-x: auto;}
table.tbl {width: 100%; direction: rtl; border-collapse: collapse; font-size: 14px;}
table.tbl th, table.tbl td {padding: 8px 10px; text-align: right !important;
  border: 0; border-bottom: 1px solid rgba(255,255,255,.18);}
table.tbl th {color: #D1FAE5; font-weight: 600;}
.stTabs [role="tablist"] {direction: rtl;}
.stTabs [role="tab"] p {font-size: 17px; font-weight: 600;}
[data-testid="stVegaLiteChart"], [data-testid="stDeckGlJsonChart"] {direction: ltr;}
[data-testid="stForm"] {padding: 18px 22px;}
[data-testid="stFormSubmitButton"] button {background: #0B3D2E; border: 1px solid #D1FAE5; border-radius: 999px;}
</style>
"""


@st.cache_resource
def get_model():
    if sys.platform == "emscripten":  # GitHub Pages build (stlite): refit with the browser's scikit-learn
        from src.web_model import build_model
        return build_model()
    return load_model()


@st.cache_data
def get_data():
    records = pd.concat([pd.read_csv(C.TRAIN_CSV), pd.read_csv(C.TEST_CSV)], ignore_index=True)
    records = clean(records).sort_values(["Date", "Record_ID"])
    geo = pd.read_csv(C.GEO_PATH)
    holdout = pd.read_csv(C.HOLDOUT_PATH)
    metrics = json.loads(C.METRICS_PATH.read_text(encoding="utf-8"))
    importance = pd.read_csv(C.IMPORTANCE_PATH)
    return records, geo, holdout, metrics, importance


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def table(frame):
    html(f'<div class="glass tbl-wrap">{frame.to_html(index=False, classes="tbl", border=0)}</div>')


def number(value):
    return f"{value:.10g}"


def missing_text(feature, fill):
    return f'غير متوفر — عُوّضت بالوسيط <bdi dir="ltr">{number(fill)}</bdi> {UNITS[feature]}'


def hero(result, heading, subtitle):
    verdict = "عاصفة / موجة غبار" if result["class"] else "جو مستقر"
    html(f'<div class="glass hero"><div class="gov">{heading}</div><div class="when">{subtitle}</div>'
         f'<div class="prob"><bdi dir="ltr">{result["probability"]:.0%}</bdi></div>'
         f'<div class="muted">احتمالية الغبار حسب النموذج</div>'
         f'<div class="line">الصنف: {verdict} · الخطورة: {result["risk"]}</div></div>')


def indicators(values, imputed):
    cells = ""
    for col in C.NUMERIC:
        head = f'<div class="name">{ICONS[col]} {LABELS[col]}</div>'
        if col in imputed:
            body = (f'<div class="missing">غير متوفر</div><div class="fill">عُوّضت بالوسيط '
                    f'<bdi dir="ltr">{number(imputed[col])}</bdi> {UNITS[col]}</div>')
        else:
            body = (f'<div class="value"><bdi dir="ltr">{number(values[col])}</bdi></div>'
                    f'<div class="unit">{UNITS[col]}</div>')
        cells += f'<div class="glass cell">{head}{body}</div>'
    html(f'<div class="grid">{cells}</div>')


def risk_bar(probability):
    bounds = [0.0] + [min(upper, 1.0) for upper, _ in C.RISK_LEVELS]
    labels = [label for _, label in C.RISK_LEVELS]
    # Colour stops sit in the middle of each band; "to left" so that low risk starts on the right.
    stops = ", ".join(f"{RISK_COLORS[label]} {(lo + hi) * 50:.0f}%"
                      for label, lo, hi in zip(labels, bounds, bounds[1:]))
    ticks = "".join(f'<div class="tick" style="right:{b:.0%}"></div>' for b in bounds[1:-1])
    scale = "".join(f'<div style="width:{(hi - lo):.0%}">{label}</div>'
                    for label, lo, hi in zip(labels, bounds, bounds[1:]))
    html(f'<div class="glass"><div class="muted">مستوى الخطورة</div>'
         f'<div class="bar" style="background:linear-gradient(to left, {stops})">{ticks}'
         f'<div class="marker" style="right:{probability:.1%}"></div></div>'
         f'<div class="scale">{scale}</div></div>')


def factors_card(result, names_ar):
    rows = ""
    for f in result["factors"]:
        name, value = f["feature"], f["value"]
        if name in result["imputed"]:
            shown = missing_text(name, result["imputed"][name])
        elif name == "Governorate":
            shown = names_ar.get(value, value)
        elif name in C.NUMERIC:
            shown = f'<bdi dir="ltr">{number(value)}</bdi> {UNITS[name]}'
        else:
            shown = f'<bdi dir="ltr">{value}</bdi>'
        arrow = "▲" if f["effect"] > 0 else "▼"
        rows += (f'<div class="factor"><span>{arrow} <b>{LABELS[name]}</b>: {shown}</span>'
                 f'<span>{f["direction"]} ({abs(f["effect"]) * 100:.1f} نقطة مئوية)</span></div>')
    rows = rows or "<div>لا يوجد عامل منفرد يغيّر النتيجة.</div>"
    html(f'<div class="glass"><b>أهم العوامل لهذا التوقع</b>{rows}'
         f'<div class="muted">التأثير = فرق الاحتمالية عند استبدال القيمة بقيمة مرجعية من بيانات التدريب.</div></div>')


def result_view(result, values, heading, subtitle, names_ar):
    hero(result, heading, subtitle)
    indicators(values, result["imputed"])
    risk_bar(result["probability"])
    factors_card(result, names_ar)


st.set_page_config(page_title="IRAQ DUSTGUARD AI", page_icon="🌪️", layout="centered")
html(CSS)

model = get_model()
records, geo, holdout, metrics, importance = get_data()
names_ar = dict(zip(geo.Governorate, geo.name_ar))
split = metrics["split"]

st.title("🌪️ IRAQ DUSTGUARD AI")
html('<div class="notice">⚠️ بيانات تاريخية من ملف المسابقة، وليست طقساً مباشراً • ليس إنذاراً رسمياً • '
     'لا يستخدم التطبيق GPS ولا أي مصدر طقس مباشر.</div>')

tab_home, tab_map, tab_forecast, tab_about = st.tabs(["الرئيسية", "الخريطة", "التوقعات", "عن النموذج"])

with tab_home:
    gov = st.selectbox("اختر المحافظة", sorted(records.Governorate.dropna().unique()),
                       format_func=lambda g: names_ar.get(g, g))
    latest = records[records.Governorate == gov].iloc[-1]
    current = predict(latest.to_dict(), model)
    result_view(current, latest, names_ar.get(gov, gov), f"آخر سجل متوفر بتاريخ {latest.Date}", names_ar)

with tab_map:
    st.subheader("خريطة الخطورة")
    st.caption("لون الدائرة حسب النموذج على آخر سجل متوفر لكل محافظة (التواريخ تختلف).")
    points = []
    for _, g in geo.iterrows():
        subset = records[records.Governorate == g.Governorate]
        if subset.empty:
            continue
        row = subset.iloc[-1]
        r = predict(row.to_dict(), model)
        colour = RISK_COLORS[r["risk"]].lstrip("#")
        points.append({"lat": g.lat, "lon": g.lon, "name": g.name_ar, "date": row.Date,
                       "p": f"{r['probability']:.0%}", "risk": r["risk"],
                       "color": [int(colour[i:i + 2], 16) for i in (0, 2, 4)] + [215]})
    st.pydeck_chart(pdk.Deck(
        map_provider="carto", map_style=POSITRON,
        initial_view_state=pdk.ViewState(latitude=33.2, longitude=43.7, zoom=5),
        layers=[pdk.Layer("ScatterplotLayer", data=points, get_position="[lon, lat]", get_fill_color="color",
                          get_radius=45000, radius_min_pixels=14, stroked=True,
                          get_line_color=[11, 61, 46], line_width_min_pixels=2, pickable=True)],
        tooltip={"html": '<div dir="rtl"><b>{name}</b><br/>الاحتمالية: {p}<br/>الخطورة: {risk}'
                         '<br/>تاريخ السجل: {date}</div>',
                 "style": {"backgroundColor": "#0B3D2E", "color": "#FFFFFF", "borderRadius": "12px"}}),
        height=470)
    legend = "".join(f'<span><span class="dot" style="background:{c}"></span>{label}</span>'
                     for label, c in RISK_COLORS.items())
    html(f'<div class="glass legend">{legend}</div>')
    table(pd.DataFrame([{"المحافظة": p["name"], "تاريخ السجل": p["date"], "الاحتمالية": p["p"],
                         "الخطورة": p["risk"]} for p in points]))
    st.caption("الإحداثيات مرجع تقريبي من geo/governorates.csv. خلفية الخريطة (CARTO) تحتاج إنترنت.")

with tab_forecast:
    st.subheader(f"التوقع مقابل الفعلي — {names_ar.get(gov, gov)}")
    st.caption(f"فترة الاختبار من {split['holdout']['start']} إلى {split['holdout']['end']}، "
               "والنموذج لم يتدرب عليها. تتغير المحافظة من تبويب «الرئيسية».")
    part = holdout[holdout.Governorate == gov].rename(
        columns={"Date": "التاريخ", "actual": "الفعلي", "probability": "الاحتمالية"})
    base = alt.Chart(part).encode(x=alt.X("التاريخ:T", title="التاريخ"))
    tip = [alt.Tooltip("التاريخ:T"), alt.Tooltip("الفعلي:Q"), alt.Tooltip("الاحتمالية:Q", format=".0%")]
    line = base.mark_line(color="#D1FAE5").encode(
        y=alt.Y("الاحتمالية:Q", title="الاحتمالية / الفعلي", scale=alt.Scale(domain=[0, 1.05])))
    dots = base.mark_circle(size=70, color="#FFFFFF").encode(y="الفعلي:Q", tooltip=tip)
    threshold = alt.Chart(pd.DataFrame({"y": [C.DECISION_THRESHOLD]})).mark_rule(
        strokeDash=[5, 5], color="#FACC15").encode(y="y:Q")
    chart = (line + dots + threshold).properties(height=300, background="transparent")
    st.altair_chart(chart, width="stretch")
    st.caption("الخط: الاحتمالية المتوقعة. النقاط: الحالة الفعلية (1 = غبار، 0 = مستقر). الخط المتقطع: حد القرار.")
    with st.expander("جدول التوقعات مقابل الفعلي"):
        table(pd.DataFrame({
            "التاريخ": part["التاريخ"], "الاحتمالية": part["الاحتمالية"].map("{:.0%}".format),
            "التوقع": (part["الاحتمالية"] >= C.DECISION_THRESHOLD).map({True: "غبار", False: "مستقر"}),
            "الفعلي": part["الفعلي"].map({1: "غبار", 0: "مستقر"})}))

    st.subheader("إدخال يدوي للقيم الجوية")
    st.caption(f"المحافظة: {names_ar.get(gov, gov)}. فعّل «غير متوفر» لتجربة حالة القيمة المفقودة. "
               "القيمة المستحيلة فيزيائياً تُعامل كمفقودة.")
    with st.form("manual"):
        date = st.date_input("التاريخ", value=pd.to_datetime(latest.Date))
        entered, unavailable = {}, {}
        columns = st.columns(2)
        for i, col in enumerate(C.NUMERIC):
            known = pd.notna(latest[col])
            with columns[i % 2]:
                entered[col] = st.number_input(
                    f"{LABELS[col]} ({UNITS[col]})", value=float(latest[col] if known else current["imputed"][col]),
                    format="%.3f" if col == "NDVI_Index" else "%.1f", key=f"{gov}-{col}")
                unavailable[col] = st.checkbox("غير متوفر", value=not known, key=f"{gov}-{col}-na")
        submitted = st.form_submit_button("احسب التوقع")
    if submitted:
        values = {col: None if unavailable[col] else entered[col] for col in C.NUMERIC}
        manual = predict({"Date": str(date), "Governorate": gov, **values}, model)
        result_view(manual, values, "نتيجة الإدخال اليدوي",
                    f"{names_ar.get(gov, gov)} — {date}", names_ar)

with tab_about:
    st.subheader("عن النموذج")
    html(f'<div class="glass">النموذج المختار: <b>{metrics["selected_model"]}</b>. تقسيم زمني عند '
         f'<bdi dir="ltr">{split["cutoff"]}</bdi>: تدريب {split["train"]["rows"]} سجل، '
         f'اختبار {split["holdout"]["rows"]} سجل. الاختيار حسب أعلى CV F1 على فترة التدريب فقط.</div>')

    st.markdown("**المقاييس على فترة الاختبار**")
    no_pm10 = metrics["ablation_without_pm10"]
    configs = dict(metrics["models"])
    configs["RandomForest بدون PM10"] = no_pm10
    configs["تخمين «عاصفة» دائماً"] = {"holdout": metrics["baseline_always_storm"]}
    headers = {"accuracy": "الصحة (Accuracy)", "f1": "F1", "precision": "الدقة (Precision)",
               "recall": "الاستدعاء (Recall)", "roc_auc": "ROC-AUC"}
    table(pd.DataFrame([
        {"النموذج": name,
         "CV F1 (تدريب)": f"{m['cv_f1_mean']:.3f}" if "cv_f1_mean" in m else "—",
         **{ar: f"{m['holdout'][k]:.3f}" for k, ar in headers.items()}}
        for name, m in configs.items()]))

    st.markdown("**أهمية الخصائص (permutation importance على فترة الاختبار)**")
    table(pd.DataFrame({
        "الخاصية": importance["feature"].map(lambda f: LABELS.get(f, f)),
        "متوسط الأهمية": importance["importance_mean"].map("{:.4f}".format),
        "الانحراف المعياري": importance["importance_std"].map("{:.4f}".format)}))

    html('<div class="glass"><b>القيود</b><ul>'
         '<li>PM10 قياس متزامن مع السجل ويكاد يحدد الهدف وحده: النموذج يصنّف حالة السجل ولا يتنبأ بأيام قادمة.</li>'
         f'<li>بدون PM10 تنزل الصحة على فترة الاختبار إلى {no_pm10["holdout"]["accuracy"]:.3f}.</li>'
         f'<li>فترة الاختبار صغيرة ({split["holdout"]["rows"]} سجل) وأغلبها عواصف.</li>'
         '<li>خمس محافظات فقط. لا GPS ولا طقس مباشر. ليس إنذاراً رسمياً.</li>'
         '<li>العوامل المعروضة تغيّر خاصية واحدة كل مرة، وليست علاقة سببية.</li></ul></div>')
