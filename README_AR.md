# موقع مشروع السيارات

## الملفات
- `app.py`: واجهة الموقع باللغة العربية.
- `best_price_model.joblib`: نموذج Random Forest لتوقع السعر.
- `car_damage_model.keras`: نموذج تصنيف أضرار الصور.
- `UsedCarsSA_Cleaned.csv`: بيانات السيارات.

## تشغيل الموقع على جهازك
1. ثبّت Python 3.10 أو 3.11 (موصى به لتوافق TensorFlow).
2. افتح Terminal أو Command Prompt داخل مجلد المشروع.
3. نفّذ:
   ```bash
   python -m venv .venv
   ```
4. فعّل البيئة:
   - Windows: `.venv\Scripts\activate`
5. ثبّت المكتبات:
   ```bash
   pip install -r requirements.txt
   ```
6. شغّل الموقع:
   ```bash
   streamlit run app.py
   ```

## ملاحظات مهمة
- تم تثبيت scikit-learn على 1.6.1 لأن نموذج Random Forest المرفق محفوظ بهذا الإصدار.
- نموذج السعر ونموذج الصور مستقلان؛ نتيجة تصنيف الضرر لا تعدّل السعر تلقائيًا.
- إذا ظهرت رسالة اختلاف أعمدة الإدخال، أرسلها لي لمطابقة مدخلات النموذج مع كود التدريب.
