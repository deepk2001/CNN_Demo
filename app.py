import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import time


# -----------------------------
# CNN MODEL
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3)
        self.conv2 = nn.Conv2d(8, 16, 3)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(16 * 5 * 5, 10)

    def forward(self, x):
        layers = {}
        x = self.conv1(x)
        layers["Conv1"] = x
        x = torch.relu(x)
        layers["ReLU1"] = x
        x = self.pool(x)
        layers["Pool1"] = x
        x = self.conv2(x)
        layers["Conv2"] = x
        x = torch.relu(x)
        layers["ReLU2"] = x
        x = self.pool(x)
        layers["Pool2"] = x
        x = x.view(x.size(0), -1)
        layers["Flatten"] = x
        x = self.fc1(x)
        layers["Output"] = x
        return x, layers


# -----------------------------
# MODEL, LOSS, OPTIMIZER
# -----------------------------
model = CNN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.CrossEntropyLoss()

# -----------------------------
# IMAGE TRANSFORM
# -----------------------------
transform = transforms.Compose(
    [transforms.Grayscale(), transforms.Resize((28, 28)), transforms.ToTensor()]
)


# -----------------------------
# VISUAL HELPERS
# -----------------------------
def show_feature_maps(feature):
    f = feature.detach().numpy()
    channels = f.shape[1]
    cols = min(channels, 6)
    fig, axes = plt.subplots(1, cols, figsize=(12, 2))
    for i in range(cols):
        axes[i].imshow(f[0, i], cmap="gray")
        axes[i].axis("off")
    st.pyplot(fig)


def show_kernels(weights):
    w = weights.detach().numpy()
    filters = w.shape[0]
    cols = min(filters, 6)
    fig, axes = plt.subplots(1, cols, figsize=(12, 2))
    for i in range(cols):
        axes[i].imshow(w[i, 0], cmap="coolwarm")
        axes[i].axis("off")
    st.pyplot(fig)


# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("CNN Forward + Backprop Learning Demo")

uploaded = st.file_uploader("Upload a handwritten digit image")

if uploaded:
    image = Image.open(uploaded)
    st.image(image, caption="Input Image")
    img = transform(image).unsqueeze(0)
    label = st.number_input("Correct Label (0-9)", 0, 9, 0)
    target = torch.tensor([label])

    # -----------------------------
    # FORWARD PASS
    # -----------------------------
    st.header("📤 Forward Pass - Before Training")
    output, layers = model(img)
    for name, layer in layers.items():
        st.subheader(name)
        st.write("Shape:", list(layer.shape))
        if len(layer.shape) == 4:
            show_feature_maps(layer)
        elif len(layer.shape) == 2:
            fig, ax = plt.subplots()
            ax.imshow(
                layer.detach().numpy().reshape(1, -1), aspect="auto", cmap="viridis"
            )
            st.pyplot(fig)
        else:
            fig, ax = plt.subplots()
            ax.bar(range(10), layer.detach().numpy()[0])
            st.pyplot(fig)

    pred_before = torch.argmax(output)
    st.success(f"Prediction BEFORE training: {pred_before.item()}")

    # -----------------------------
    # LOSS
    # -----------------------------
    loss = criterion(output, target)
    st.write("Loss:", float(loss))

    # -----------------------------
    # BACKPROPAGATION & PARAMETER UPDATE
    # -----------------------------
    st.header("🔄 Backpropagation & Parameter Updates")
    optimizer.zero_grad()
    loss.backward()

    # Visualize Conv layer parameter updates
    learning_rate = optimizer.param_groups[0]["lr"]
    layers_to_show = {"Conv1": model.conv1, "Conv2": model.conv2}
    for name, layer in layers_to_show.items():
        st.subheader(f"{name} - Parameter Update Visualization")
        weights_before = layer.weight.data.clone()
        grads = layer.weight.grad
        w_before = weights_before.detach().numpy()
        g = grads.detach().numpy()
        cols = min(4, w_before.shape[0])
        fig, axes = plt.subplots(3, cols, figsize=(12, 6))
        for i in range(cols):
            # Weight before
            axes[0, i].imshow(w_before[i, 0], cmap="coolwarm")
            axes[0, i].set_title("Weight Before")
            axes[0, i].axis("off")
            # Gradient
            axes[1, i].imshow(g[i, 0], cmap="bwr")
            axes[1, i].set_title("Gradient")
            axes[1, i].axis("off")
            # Updated weight
            updated = w_before[i, 0] - learning_rate * g[i, 0]
            axes[2, i].imshow(updated, cmap="coolwarm")
            axes[2, i].set_title("Weight After")
            axes[2, i].axis("off")
        st.pyplot(fig)
    st.write("Update rule: weight_new = weight_old − learning_rate × gradient")

    # Apply optimizer step
    optimizer.step()
    st.success("Weights Updated")

    # -----------------------------
    # FORWARD PASS AFTER TRAINING
    # -----------------------------
    st.header("📤 Forward Pass - After Training")
    new_output, new_layers = model(img)
    for name, layer in new_layers.items():
        st.subheader(name)
        if len(layer.shape) == 4:
            show_feature_maps(layer)
    pred_after = torch.argmax(new_output)
    st.success(f"Prediction AFTER training: {pred_after.item()}")
