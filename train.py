"""
Iris Classifier Training Script
Bu script, iris_model.pth dosyasını oluşturmak için kullanılır.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torchmetrics.classification import MulticlassAccuracy
from model import IrisClassifier

# Veriyi yükle
iris = load_iris()
X = iris.data
y = iris.target

# Veriyi normalize et
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# PyTorch tensor'a dönüştür
x_train = torch.FloatTensor(X_train)
x_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# Cihaz ayarla
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan cihaz: {device}")

# Model, loss ve optimizer ayarla
model = IrisClassifier().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
accuracy = MulticlassAccuracy(num_classes=3).to(device)

# Veriyi cihaza taşı
x_train = x_train.to(device)
x_test = x_test.to(device)
y_train = y_train.to(device)
y_test = y_test.to(device)

# Eğitim döngüsü
epochs = 200
for epoch in range(epochs):
    # Training
    model.train()
    logits = model(x_train)
    loss = loss_fn(logits, y_train)

    pred = torch.softmax(logits, dim=1).argmax(dim=1)
    acc = accuracy(pred, y_train).item() * 100

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Validation
    model.eval()
    with torch.inference_mode():
        test_logits = model(x_test)
        test_loss = loss_fn(test_logits, y_test)
        test_pred = torch.softmax(test_logits, dim=1).argmax(dim=1)
        test_acc = accuracy(test_pred, y_test).item() * 100

    if epoch % 10 == 0:
        print(f"Epoch: {epoch:3d} | Train Loss: {loss.item():.4f} | Train Acc: {acc:6.2f}% | Test Loss: {test_loss.item():.4f} | Test Acc: {test_acc:6.2f}%")

# Modeli kaydet
MODEL_PATH = "iris_model.pth"
torch.save(model.state_dict(), MODEL_PATH)
print(f"\n✅ Model başarıyla kaydedildi: {MODEL_PATH}")
