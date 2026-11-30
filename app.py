import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent
PRICE_MODEL_PATH = ROOT / "best_price_model.joblib"
DAMAGE_MODEL_PATH = ROOT / "car_damage_model.keras"
DATA_PATH = ROOT / "UsedCarsSA_Cleaned.csv"

st.set_page_config(page_title="تقدير أسعار السيارات", page_icon="🚗", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] { direction: rtl; text-align: right; }
.block-container { max-width: 1150px; padding-top: 2rem; }
div[data-testid="stForm"] { border-radius: 14px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_price_model():
    # The supplied model was serialized with scikit-learn 1.6.1.
    return joblib.load(PRICE_MODEL_PATH)

@st.cache_resource
def load_damage_model():
    import tensorflow as tf
    return tf.keras.models.load_model(DAMAGE_MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

if not PRICE_MODEL_PATH.exists() or not DAMAGE_MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("ملفات النماذج أو البيانات غير موجودة. تأكد أنها بجانب app.py.")
    st.stop()

data = load_data()
price_model = load_price_model()

st.title("🚗 نظام تقدير أسعار السيارات وتصنيف الضرر")
st.write("استخدم نموذج توقع السعر أو ارفع صورة لتصنيف مستوى الضرر. كل نموذج يعمل بشكل مستقل.")

tab_price, tab_damage, tab_about = st.tabs(["توقع سعر سيارة", "تصنيف ضرر صورة", "عن المشروع"])

with tab_price:
    st.subheader("توقع السعر التقريبي")
    st.caption("أدخل مواصفات السيارة. التوقع تقريبي ويتأثر بجودة البيانات وتنوعها.")
    # Keep only model training columns: the fitted pipeline selects its own columns.
    excluded = {"Price", "Car_ID", "Image_File", "Image_Task"}
    feature_cols = [c for c in data.columns if c not in excluded]
    # Prefer known user-facing fields, retaining only those present in the data.
    preferred = ["Make", "Type", "Year", "Origin", "Color", "Options",
                 "Engine_Size", "Fuel_Type", "Gear_Type", "Mileage", "Region",
                 "Damage_Severity"]
    feature_cols = [c for c in preferred if c in feature_cols] + [c for c in feature_cols if c not in preferred]

    def choices(col, fallback):
        if col in data:
            vals = data[col].dropna().unique().tolist()
            try:
                vals = sorted(vals)
            except Exception:
                pass
            return vals or fallback
        return fallback

    with st.form("price_form"):
        c1, c2, c3 = st.columns(3)
        values = {}
        with c1:
            values["Make"] = st.selectbox("الشركة", choices("Make", ["Toyota", "Hyundai", "Nissan"]))
            values["Type"] = st.selectbox("نوع السيارة / الموديل", choices("Type", ["Camry", "Sonata", "Sunny"]))
            values["Year"] = st.number_input("سنة الصنع", min_value=1980, max_value=2027, value=2020, step=1)
            values["Origin"] = st.selectbox("المصدر", choices("Origin", ["Saudi"]))
        with c2:
            values["Color"] = st.selectbox("اللون", choices("Color", ["White", "Black"]))
            values["Options"] = st.selectbox("الفئة / الخيارات", choices("Options", ["Standard", "Full"]))
            values["Engine_Size"] = st.number_input("حجم المحرك (لتر)", min_value=0.5, max_value=10.0, value=2.0, step=0.1)
            values["Fuel_Type"] = st.selectbox("نوع الوقود", choices("Fuel_Type", ["Gas"]))
        with c3:
            values["Gear_Type"] = st.selectbox("ناقل الحركة", choices("Gear_Type", ["Automatic", "Manual"]))
            values["Mileage"] = st.number_input("الممشى (كم)", min_value=0, max_value=1_500_000, value=100_000, step=5_000)
            values["Region"] = st.selectbox("المنطقة", choices("Region", ["Riyadh"]))
            if "Damage_Severity" in feature_cols:
                values["Damage_Severity"] = st.selectbox(
                    "حالة الضرر", choices("Damage_Severity", ["No Damage", "Minor Damage", "Moderate Damage", "Severe Damage"])
                )
        submitted = st.form_submit_button("احسب السعر التقريبي", type="primary", use_container_width=True)

    if submitted:
        row = {}
        for col in feature_cols:
            if col in values:
                row[col] = values[col]
            elif col in data.columns:
                # Use a common dataset value for any additional model input column.
                mode = data[col].mode(dropna=True)
                row[col] = mode.iloc[0] if not mode.empty else np.nan
            else:
                row[col] = np.nan
        input_df = pd.DataFrame([row], columns=feature_cols)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pred = float(np.asarray(price_model.predict(input_df)).reshape(-1)[0])
            if np.isfinite(pred):
                st.success(f"السعر المتوقع تقريبًا: {pred:,.0f} ريال سعودي")
                st.caption("هذا تقدير آلي وليس تقييمًا رسميًا أو سعر بيع مضمون.")
            else:
                st.error("لم ينتج النموذج قيمة سعر صالحة.")
        except Exception as e:
            st.error("تعذر التوقع بسبب اختلاف أعمدة الإدخال عن الأعمدة التي تدرب عليها النموذج.")
            st.code(str(e))
            st.info("إذا ظهر هذا الخطأ، نحتاج مطابقة أعمدة نموذج Random Forest مع خلية التدريب في Colab.")

with tab_damage:
    st.subheader("تصنيف مستوى الضرر من صورة")
    st.write("ارفع صورة واضحة للسيارة. النموذج يصنّف مستوى الضرر الظاهر بالصورة فقط.")
    uploaded_img = st.file_uploader("اختر صورة سيارة", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_img:
        image = Image.open(uploaded_img).convert("RGB")
        st.image(image, caption="الصورة المرفوعة", use_container_width=True)
        if st.button("حلّل الصورة", type="primary"):
            try:
                import tensorflow as tf
                model = load_damage_model()
                resized = image.resize((224, 224))
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                batch = np.expand_dims(arr, axis=0)
                probs = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
                labels = ["لا يوجد ضرر", "ضرر بسيط", "ضرر متوسط", "ضرر شديد"]
                if len(probs) != len(labels):
                    st.error(f"عدد مخرجات النموذج ({len(probs)}) لا يطابق فئات الضرر الأربع.")
                else:
                    idx = int(np.argmax(probs))
                    st.success(f"التصنيف: {labels[idx]}")
                    st.metric("ثقة النموذج", f"{probs[idx] * 100:.1f}%")
                    st.caption("نسبة الثقة هي ثقة النموذج في التصنيف، وليست نسبة الضرر الفعلية في السيارة.")
            except Exception as e:
                st.error("تعذر تحميل نموذج الصور أو تحليل الصورة.")
                st.code(str(e))

with tab_about:
    st.subheader("عن المشروع")
    st.write("""
    مشروع ذكاء اصطناعي لتقدير أسعار السيارات المستعملة وتصنيف مستوى الضرر الظاهر في صور السيارات.

    - نموذج Random Forest لتوقع السعر التقريبي.
    - نموذج MobileNetV2 لتصنيف صورة السيارة إلى: لا يوجد ضرر، ضرر بسيط، ضرر متوسط، أو ضرر شديد.
    - النموذجان منفصلان في الموقع؛ تصنيف الضرر لا يغيّر السعر تلقائيًا.
    """)
    st.caption(f"عدد سجلات ملف البيانات المرفق: {len(data):,}")
