import os
import zipfile
import hashlib
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd
import plotly.graph_objects as go
import gdown

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ckd_model.joblib"
ZIP_PATH = BASE_DIR / "ckd_source_package.zip"
DRIVE_FILE_ID = "14c8wOx35KXsrt2KJynqh9drdzZ1pN9_B"
EXPECTED_MODEL_SHA256 = "0e9ae8dd70d0314d4141a7397b23e70f838da608ba70a0e82ebbee645836b817"

def ensure_model():
    if not MODEL_PATH.exists():
        downloaded = gdown.download(
            id=DRIVE_FILE_ID,
            output=str(ZIP_PATH),
            quiet=False,
            fuzzy=True
        )
        if not downloaded or not ZIP_PATH.exists():
            raise RuntimeError(
                "دریافت فایل مدل از Google Drive ناموفق بود. "
                "دسترسی فایل باید روی Anyone with the link تنظیم شده باشد."
            )
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            if "ckd_model.joblib" not in archive.namelist():
                raise RuntimeError("فایل ckd_model.joblib در ZIP پیدا نشد.")
            archive.extract("ckd_model.joblib", BASE_DIR)

    digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    if digest != EXPECTED_MODEL_SHA256:
        raise RuntimeError("اعتبارسنجی فایل مدل ناموفق بود؛ فایل دریافتی با مدل اصلی مطابقت ندارد.")

ensure_model()
model = joblib.load(MODEL_PATH)

features = [
    "age","bp","sg","al","su","rbc","pc","pcc","ba",
    "bgr","bu","sc","sod","pot","hemo","pcv","wbcc",
    "rbcc","htn","dm","cad","appet","pe","ane"
]

labels = {
    "age":"سن", "bp":"فشار خون", "sg":"وزن مخصوص ادرار",
    "al":"آلبومین ادرار", "su":"قند ادرار",
    "rbc":"گلبول قرمز ادرار", "pc":"پیوسیت",
    "pcc":"توده سلولی", "ba":"باکتری",
    "bgr":"قند خون تصادفی", "bu":"اوره خون",
    "sc":"کراتینین سرم", "sod":"سدیم", "pot":"پتاسیم",
    "hemo":"هموگلوبین", "pcv":"حجم سلولی فشرده",
    "wbcc":"شمارش گلبول سفید", "rbcc":"شمارش گلبول قرمز",
    "htn":"فشار خون بالا", "dm":"دیابت",
    "cad":"بیماری عروق کرونر", "appet":"اشتها",
    "pe":"ادم محیطی", "ane":"کم‌خونی"
}
numeric = [
    "age","bp","sg","al","su","bgr","bu","sc",
    "sod","pot","hemo","pcv","wbcc","rbcc"
]
defaults = {
    "age":48, "bp":80, "sg":1.020, "al":0, "su":0,
    "bgr":121, "bu":36, "sc":1.2, "sod":138,
    "pot":4.5, "hemo":13, "pcv":40, "wbcc":8000,
    "rbcc":4.5
}
choices = {
    "rbc":["normal","abnormal"], "pc":["normal","abnormal"],
    "pcc":["notpresent","present"], "ba":["notpresent","present"],
    "htn":["no","yes"], "dm":["no","yes"], "cad":["no","yes"],
    "appet":["good","poor"], "pe":["no","yes"], "ane":["no","yes"]
}

def predict(*values):
    row = dict(zip(features, values))
    df = pd.DataFrame([row], columns=features)
    for feature in numeric:
        df[feature] = pd.to_numeric(df[feature], errors="coerce")
    if df.isnull().any().any():
        return "لطفاً همهٔ مقادیر عددی را کامل و معتبر وارد کنید.", None, ""

    predicted_class = int(model.predict(df)[0])
    raw_probabilities = model.predict_proba(df)[0]
    probability_by_class = {
        int(class_label): float(probability)
        for class_label, probability in zip(model.classes_, raw_probabilities)
    }
    ckd_probability = probability_by_class.get(0, 0.0)
    non_ckd_probability = probability_by_class.get(1, 0.0)

    result = (
        "مدل احتمال بیماری مزمن کلیه (CKD) را بیشتر ارزیابی کرده است."
        if predicted_class == 0
        else "مدل بیماری مزمن کلیه (CKD) را شناسایی نکرده است."
    )
    fig = go.Figure(data=[go.Bar(
        x=["CKD", "عدم CKD"],
        y=[ckd_probability * 100, non_ckd_probability * 100],
        text=[f"{ckd_probability * 100:.1f}%", f"{non_ckd_probability * 100:.1f}%"],
        textposition="outside"
    )])
    fig.update_layout(
        title="احتمال‌های خروجی واقعی مدل",
        yaxis_title="احتمال (%)",
        yaxis_range=[0, 110],
        xaxis_title="طبقه",
        template="plotly_white"
    )
    note = (
        "این سامانه صرفاً یک نمونهٔ پژوهشی/آموزشی است و اعتبارسنجی بالینی مستقل ندارد. "
        "خروجی آن تشخیص پزشکی یا جایگزین نظر پزشک نیست."
    )
    return result, fig, note

inputs = []
for feature in features:
    if feature in numeric:
        inputs.append(gr.Number(label=labels[feature], value=defaults.get(feature)))
    else:
        inputs.append(gr.Dropdown(
            choices=choices[feature], value=choices[feature][0], label=labels[feature]
        ))

demo = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs=[
        gr.Textbox(label="نتیجهٔ پیش‌بینی"),
        gr.Plot(label="نمودار احتمال"),
        gr.Textbox(label="محدودیت استفاده")
    ],
    title="سامانهٔ پژوهشی پیش‌بینی بیماری مزمن کلیه",
    description="مدل یادگیری ماشین Random Forest | ورود ۲۴ ویژگی"
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860"))
    )
