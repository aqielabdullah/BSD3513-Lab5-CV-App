import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

# 1. Page config
st.set_page_config(
    page_title="CPU Image Classification with PyTorch & Streamlit",
    page_icon="🖼️",
    layout="centered"
)

st.title("CPU Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (Pretrained on ImageNet)** + Streamlit")

# 2. Configure CPU device
device = torch.device("cpu")
st.caption(f"Running inference on: **{device.type.upper()}**")

# 3. Utility: Load model, weights transforms, and labels
@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    preprocess = weights.transforms()
    labels = weights.meta["categories"]
    return model, preprocess, labels

model, preprocess, labels = load_model()

# 4. File uploader UI
uploaded_file = st.file_uploader(
    "Upload an image (JPG or PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # 5. Preprocess & CPU inference

    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)  # Shape: [1, 3, 224, 224]

    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = F.softmax(outputs[0], dim=0)

    # 6. Top-5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    st.subheader("🔍 Top-5 Predictions")
    for i in range(top5_prob.size(0)):
        st.write(
            f"**{i + 1}. {labels[top5_catid[i]]}** — "
            f"Probability: {top5_prob[i].item():.4f} ({top5_prob[i].item():.2%})"
        )

    # 7. Results table & bar chart visualization
    st.subheader("📊 Prediction Probabilities")
    df = pd.DataFrame({
        "Class": [labels[idx] for idx in top5_catid],
        "Probability": [float(p) for p in top5_prob]
    })

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.bar_chart(df, x="Class", y="Probability")

else:
    st.info("👆 Please upload a JPG or PNG image to start classification.")