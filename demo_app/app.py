# Streamlit demo for Project 1 (Flower Classification).
# Run from the repository root:  streamlit run demo_app/app.py
# Checkpoints are expected in demo_app/models/ (see demo_app/models/README.md).
import pathlib
import sys

import streamlit as st
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model_utils import CHECKPOINTS, MODELS_DIR, checkpoint_status, load_predictor, predict_topk

st.set_page_config(page_title="Flower Classification Demo", layout="wide")
st.title("Flower Classification - Interactive Demo")
st.write("Upload a flower photo (or pick a sample) and the trained models will predict the species. "
         "The **Ensemble** averages the four CNNs and was the best system on the test set (accuracy 0.882); "
         "the best single model is ResNet50 fine-tuned (0.870).")

with st.sidebar:
    st.header("Model")
    mode = st.selectbox("Predictor", ["ensemble", "resnet", "vgg", "googlenet", "custom"],
                       format_func=lambda m: {"ensemble": "Ensemble (all 4 CNNs) - recommended",
                                              "resnet": "ResNet50 fine-tuned (best single)",
                                              "vgg": "VGG16 fine-tuned",
                                              "googlenet": "GoogLeNet fine-tuned",
                                              "custom": "CustomCNN from scratch"}[m])
    st.header("Checkpoints (demo_app/models/)")
    for name, ok in checkpoint_status().items():
        st.write(("OK  " if ok else "MISSING  ") + CHECKPOINTS[name])
    st.caption("Download the *_best.pt files from the run output folder out/ on Google Drive "
               "(My Drive/DL_results/project1/out) into demo_app/models/. First launch also downloads "
               "the public ImageNet backbones from torchvision (internet required once).")
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    res_csv = repo_root / "results" / "project1" / "test_results.csv"
    if res_csv.exists():
        st.header("Final test results (3,712 images)")
        import pandas as pd
        st.dataframe(pd.read_csv(res_csv), use_container_width=True)

samples_dir = pathlib.Path(__file__).resolve().parent / "assets" / "samples"
st.subheader("1) Choose an image")
uploaded = st.file_uploader("Upload a flower image", type=["png", "jpg", "jpeg", "webp"])
sample_cols = st.columns(5)
sample_files = sorted(samples_dir.glob("*.png")) if samples_dir.exists() else []
picked = None
for col, f in zip(sample_cols, sample_files):
    with col:
        st.image(Image.open(f), caption=f.stem.replace("_", " "), use_container_width=True)
        if st.button("Use", key=f.stem):
            picked = f

image = None
if picked is not None:
    image = Image.open(picked)
elif uploaded is not None:
    image = Image.open(uploaded)

if image is not None:
    st.subheader("2) Prediction")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(image, caption="Input image", use_container_width=True)
    with c2:
        if st.button("Predict", type="primary"):
            try:
                with st.spinner("Loading model(s) and predicting..."):
                    models = load_predictor(mode)
                    top = predict_topk(models, image, topk=5)
            except FileNotFoundError as e:
                st.error(str(e))
            else:
                st.metric("Predicted species", top[0][0])
                st.write(f"Confidence: **{top[0][1]:.1%}**")
                st.write("Top-5 predictions:")
                import pandas as pd
                st.bar_chart(pd.DataFrame({"species": [t[0] for t in top], "probability": [t[1] for t in top]}).set_index("species"))
else:
    st.info("Upload an image above, or click Use under a sample image.")
