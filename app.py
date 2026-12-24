
import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
from PIL import Image
import pandas as pd
from datetime import datetime

st.set_page_config(
    page_title="AI Product Quality Inspection",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 AI-Based Product Quality Inspection System")
st.write("Upload a plastic bottle image and check its quality.")

@st.cache_resource
def load_models():
    feature_model = tf.keras.models.load_model(
        "feature_extractor.keras"
    )

    saved_data = joblib.load("quality_classifier.joblib")

    classifier = saved_data["classifier"]
    class_indices = saved_data["class_indices"]

    return feature_model, classifier, class_indices


try:
    feature_model, classifier, class_indices = load_models()
    st.success("AI Model Loaded Successfully!")
except Exception as e:
    st.error("Model loading failed. Please check model files.")
    st.exception(e)
    st.stop()


st.sidebar.header("Product Information")

product_id = st.sidebar.text_input("Product ID")
category = st.sidebar.selectbox(
    "Product Category",
    ["Plastic Bottle", "Other"]
)
material = st.sidebar.text_input(
    "Material",
    value="Plastic"
)
batch_number = st.sidebar.text_input("Batch Number")
lighting = st.sidebar.selectbox(
    "Lighting Condition",
    ["Normal", "Bright", "Low"]
)
view = st.sidebar.selectbox(
    "Image View",
    ["Front", "Side", "Top"]
)

st.subheader("Upload Product Image")

uploaded_file = st.file_uploader(
    "Choose a bottle image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Product Image",
        width=350
    )

    if st.button("Inspect Product Quality"):

        with st.spinner("Analyzing product..."):

            resized_image = image.resize((224, 224))

            image_array = np.array(
                resized_image
            ).astype("float32") / 255.0

            image_array = np.expand_dims(
                image_array,
                axis=0
            )

            features = feature_model.predict(
                image_array,
                verbose=0
            )

            prediction = classifier.predict(features)[0]

            probabilities = classifier.predict_proba(
                features
            )[0]

            class_names = {
                value: key
                for key, value in class_indices.items()
            }

            result = class_names[int(prediction)]

            damaged_index = class_indices["DAMAGED"]

            damaged_probability = (
                probabilities[damaged_index] * 100
            )

            st.subheader("Inspection Result")

            if result == "OK":
                st.success("✅ Product Quality: OK")
            else:
                st.error("❌ Product Quality: DAMAGED")

            st.metric(
                "Estimated Damaged Probability",
                f"{damaged_probability:.2f}%"
            )

            st.progress(
                float(damaged_probability / 100)
            )

            if damaged_probability >= 50:
                st.warning("Please inspect this product manually.")
            else:
                st.info("No damage detected by the model.")

            report = {
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Product ID": product_id,
                "Category": category,
                "Material": material,
                "Batch Number": batch_number,
                "Lighting": lighting,
                "View": view,
                "Result": result,
                "Damaged Probability": round(
                    damaged_probability, 2
                )
            }

            report_df = pd.DataFrame([report])

            st.subheader("Inspection Report")

            st.dataframe(
                report_df,
                use_container_width=True
            )

            csv = report_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Inspection Report",
                data=csv,
                file_name="product_inspection_report.csv",
                mime="text/csv"
            )

st.divider()

st.caption(
    "AI-Based Product Quality Inspection System | "
    "MobileNetV2 + Logistic Regression"
)
 
