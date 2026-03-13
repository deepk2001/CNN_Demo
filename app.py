import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt


class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 8, 3)
        self.conv2 = nn.Conv2d(8, 16, 3)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(16 * 5 * 5, 10)

    def forward(self, x):

        layer_outputs = {}

        x = self.conv1(x)
        layer_outputs["conv1"] = x

        x = torch.relu(x)
        layer_outputs["relu1"] = x

        x = self.pool(x)
        layer_outputs["pool1"] = x

        x = self.conv2(x)
        layer_outputs["conv2"] = x

        x = torch.relu(x)
        layer_outputs["relu2"] = x

        x = self.pool(x)
        layer_outputs["pool2"] = x

        x = x.view(x.size(0), -1)
        layer_outputs["flatten"] = x

        x = self.fc1(x)
        layer_outputs["output"] = x

        return x, layer_outputs


model = CNN()
model.load_state_dict(torch.load("cnn_model.pth"))
model.eval()

transform = transforms.Compose(
    [transforms.Grayscale(), transforms.Resize((28, 28)), transforms.ToTensor()]
)

st.title("CNN Layer Visualization")

uploaded = st.file_uploader("Upload Image")

if uploaded:

    image = Image.open(uploaded)

    st.image(image, caption="Input Image")

    img = transform(image).unsqueeze(0)

    output, layers = model(img)

    prediction = torch.argmax(output)

    st.write("Prediction:", prediction.item())

    for name, layer in layers.items():

        st.subheader(name)

        feature_map = layer.detach().numpy()

        if len(feature_map.shape) == 4:

            fig, axes = plt.subplots(1, min(6, feature_map.shape[1]))

            for i in range(min(6, feature_map.shape[1])):
                axes[i].imshow(feature_map[0, i], cmap="gray")
                axes[i].axis("off")

            st.pyplot(fig)

        else:
            st.write(feature_map)
