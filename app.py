# app.py – FINAL DEFAULT FEATURE VERSION (Stable & Clean)
import joblib
import numpy as np
import gradio as gr
from sklearn.utils.validation import check_is_fitted

# -------------------------
# Load model files
# -------------------------
model = joblib.load("depression_model.pkl")
rfe = joblib.load("rfe_selector.pkl")
scaler = joblib.load("scaler.pkl")

check_is_fitted(model)
check_is_fitted(rfe)

# -------------------------
# 19 Features (Original Order)
# -------------------------
FEATURE_ORDER_19 = [
    'Age', 'Gender', 'Occupation', 'Sleep Hours', 'App Type',
    'Usage Time', 'Before Sleep', 'After Wake', 'Stress', 'Guilt',
    'Notif Stress', 'Sleep Quality', 'MH Impact', 'Control',
    'Compare', 'Reduce Help', 'Try Challenge', 'Mood Change',
    'Post Use Feel'
]

# -------------------------
# DEFAULT missing feature values
# -------------------------
DEFAULTS = {
    'Age': 21,
    'Gender': 0,
    'Occupation': 0,
    'Sleep Hours': 7,
    'Usage Time': 2,
    'After Wake': 1,
    'Notif Stress': 2,
    'Compare': 1,
    'Post Use Feel': 2
}

# -------------------------
# App type mapping
# -------------------------
APP_TYPE_MAP = {
    "Entertainment": 0,
    "Education": 1,
    "Social": 2,
    "Multiple": 3
}

# -------------------------
# Prediction function
# -------------------------
def predict(app_type, before_sleep, stress, guilt, sleep_quality,
            mh_impact, control, reduce_help, try_challenge, mood_change):

    # Build full 19 features USING DEFAULTS for missing
    data = {
        'Age': DEFAULTS['Age'],
        'Gender': DEFAULTS['Gender'],
        'Occupation': DEFAULTS['Occupation'],
        'Sleep Hours': DEFAULTS['Sleep Hours'],
        'App Type': APP_TYPE_MAP.get(app_type, 2),
        'Usage Time': DEFAULTS['Usage Time'],
        'Before Sleep': float(before_sleep),
        'After Wake': DEFAULTS['After Wake'],
        'Stress': float(stress),
        'Guilt': float(guilt),
        'Notif Stress': DEFAULTS['Notif Stress'],
        'Sleep Quality': float(sleep_quality),
        'MH Impact': float(mh_impact),
        'Control': float(control),
        'Compare': DEFAULTS['Compare'],
        'Reduce Help': float(reduce_help),
        'Try Challenge': float(try_challenge),
        'Mood Change': float(mood_change),
        'Post Use Feel': DEFAULTS['Post Use Feel']
    }

    # Convert to array
    X = np.array([[data[f] for f in FEATURE_ORDER_19]], dtype=float)

    # Scaler
    X_scaled = scaler.transform(X)

    # RFE → 10 features
    X_rfe = rfe.transform(X_scaled)

    # Predict class
    pred = int(model.predict(X_rfe)[0])

    # Label mapping (5 classes)
    mapping = {
        0: "Not Depressed",
        1: "Mild Depression",
        2: "Moderate Depression",
        3: "High-level Depression",
        4: "Critical Depression"
    }

    label = mapping.get(pred, "Unknown")

    try:
        prob = model.predict_proba(X_rfe)[0][pred] * 100
    except:
        prob = 0

    color = "#2E7D32" if pred == 0 else "#E53935"

    return f"""
    <div style="color:white; font-family:Inter;">
        <h2>Prediction: <span style="color:{color}">{label}</span></h2>
        <p>Confidence: <b>{prob:.2f}%</b></p>

        <div style="background:#222; height:14px; border-radius:8px;">
            <div style="width:{prob}%; height:100%;
                background:linear-gradient(90deg,#ffb74d,#ff7043); 
                border-radius:8px;">
            </div>
        </div>

        <p style="margin-top:10px;">Model: RandomForest (RFE 10 Features, 93% Accuracy)</p>
    </div>
    """

# -------------------------
# UI (Simple + Stable)
# -------------------------
# UI (Simple + Stable)
# -------------------------
with gr.Blocks() as demo:

    # Hide Gradio footer completely
    gr.HTML("""
    <style>
        .svelte-1ipelgc, footer, .footer, .built-with, .svelte-drgfjz {
            display: none !important;
            visibility: hidden !important;
            height: 0 !important;
        }
    </style>
    """)

    gr.Markdown("""
    <h1 style="text-align:center; color:#ff9800;">
        📱 Smartphone Behavior and Mental Health
    </h1>
    <h3 style="text-align:center; color:#ffa64d;">
        A Machine Learning Analysis for Bangladesh
    </h3>
    <hr>
    """)

    with gr.Row():
        # LEFT INPUT
        with gr.Column(scale=6):
            gr.Markdown("### Input Section")

            app_type = gr.Radio(
                list(APP_TYPE_MAP.keys()),
                label="App Type",
                info="Which type of apps you use the most."
            )

            before_sleep = gr.Slider(
                0, 10, 0.1,
                label="Before Sleep",
                info="Phone usage before sleep. 0 = none, 10 = very high."
            )

            stress = gr.Slider(
                0, 10, 0.1,
                label="Stress",
                info="General stress level. 0 = no stress, 10 = extreme stress."
            )

            guilt = gr.Slider(
                0, 10, 0.1,
                label="Guilt",
                info="How guilty you feel after using your phone."
            )

            sleep_quality = gr.Slider(
                0, 10, 0.1,
                label="Sleep Quality",
                info="Your sleeping quality. 0 = very poor, 10 = excellent."
            )

            mh_impact = gr.Slider(
                0, 10, 0.1,
                label="Mental Health Impact",
                info="How much mobile affects your mental health."
            )

            control = gr.Slider(
                0, 10, 0.1,
                label="Control Over Usage",
                info="How much control you have."
            )

            reduce_help = gr.Slider(
                0, 10, 0.1,
                label="Reduce Help Attempts",
                info="Attempts to reduce usage."
            )

            try_challenge = gr.Slider(
                0, 10, 0.1,
                label="Try Challenge",
                info="Attempts to reduce usage."
            )

            mood_change = gr.Slider(
                0, 10, 0.1,
                label="Mood Change",
                info="Mood change due to smartphone/social media use."
            )

            submit = gr.Button(" Predict", variant="primary")
            clear = gr.Button(" Clear")

        # RIGHT OUTPUT
        with gr.Column(scale=6):
            gr.Markdown("###  Output")

            out = gr.HTML("""
            <div style="padding:12px; background:#1f1f1f; color:#bbb; border-radius:10px;">
                Press Predict to see the result.
            </div>
            """)

    # Events
    submit.click(
        predict,
        inputs=[app_type, before_sleep, stress, guilt, sleep_quality,
                mh_impact, control, reduce_help, try_challenge, mood_change],
        outputs=out
    )

    clear.click(
        lambda: "<div style='padding:12px;background:#1f1f1f;color:#bbb;border-radius:10px;'>Cleared.</div>",
        None,
        out
    )


demo.launch(server_name="127.0.0.1", server_port=7860)
