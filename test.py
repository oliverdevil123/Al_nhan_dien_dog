import streamlit as st
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import requests
import json
@st.cache_data
def load_labels():
    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    response = requests.get(url)
    labels = response.json()
    return labels
@st.cache_resource
def load_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval() 
    return model
def preprocess_image(image):
    preprocess = transforms.Compose([
        transforms.Resize(256),            
        transforms.CenterCrop(224),         
        transforms.ToTensor(),              
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), 
    ])
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0) 
    return input_batch
labels = load_labels()
model = load_model()
st.title("Nhận diện Giống Chó bằng AI")
st.write("Tải lên ảnh một chú chó, AI sẽ cho bạn biết đó là giống gì!")
uploaded_file = st.file_uploader("Chọn một bức ảnh...", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Ảnh bạn đã tải lên', use_column_width=True)
    st.write("")
    st.write("Đang phân tích...")
    input_batch = preprocess_image(image)
    with torch.no_grad():
        output = model(input_batch)
    probabilities = torch.nn.functional.softmax(output[0], dim=0) 
    top5_prob, top5_catid = torch.topk(probabilities, 5)
    st.success("Kết quả phân tích:")
    top1_label = labels[top5_catid[0]]
    top1_score = top5_prob[0].item() * 100
    st.header(f"Đây có thể là: {top1_label}")
    st.progress(int(top1_score))
    st.write(f"Độ tự tin: {top1_score:.2f}%")
    with st.expander("Xem các khả năng khác"):
        for i in range(1, 5):
            label = labels[top5_catid[i]]
            score = top5_prob[i].item() * 100
            st.write(f"{i+1}. {label} ({score:.2f}%)")