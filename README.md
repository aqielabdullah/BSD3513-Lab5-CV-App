# BSD3513 Lab Report 5: CPU Image Classification Web App
## LIVE DEMO
https://sd24014-bsd3513-lab5-app.streamlit.app

A CPU-based computer vision web application built with **PyTorch (ResNet-18)** and **Streamlit** to classify uploaded images into ImageNet's 1,000 categories.

## Features
- Pretrained **ResNet-18** inference running strictly on CPU (`torch.device("cpu")`)
- Automated image preprocessing (`Resize`, `CenterCrop`, `ToTensor`, ImageNet `Normalize`)
- Top-5 class predictions with Softmax probabilities
- Interactive Pandas DataFrame table and bar chart visualization

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
