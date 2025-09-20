import pandas as pd
import os
import numpy as np
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt



#ảnh train
cloud_train = "cloud/clouds_train"
IMG_SIZE = (64,64)

X_train, y_train, paths_train = [], [], []
class_names = sorted(os.listdir(cloud_train))
class_to_idx = {c:i for i,c in enumerate(class_names)}

for cls in class_names:
    folder = os.path.join(cloud_train, cls)
    for fname in os.listdir(folder):
        path = os.path.join(folder, fname)
        try:
            img = Image.open(path).convert("RGB").resize(IMG_SIZE)
            X_train.append(np.array(img))
            y_train.append(class_to_idx[cls])
            paths_train.append(path)
        except:
            print("Bỏ qua lỗi file:", path)

X_train = np.array(X_train, dtype="float32") / 255.0
y_train = np.array(y_train)

print("Train:", X_train.shape, y_train.shape)
print("Classes:", class_names)



#ảnh test
cloud_test = "cloud/clouds_test"

X_test, y_test, paths_test = [], [], []

for cls in class_names:
    folder = os.path.join(cloud_test, cls)
    for fname in os.listdir(folder):
        path = os.path.join(folder, fname)
        try:
            img = Image.open(path).convert("RGB").resize(IMG_SIZE)
            X_test.append(np.array(img))
            y_test.append(class_to_idx[cls])
            paths_test.append(path)
        except:
            print("Bỏ qua lỗi file:", path)

X_test = np.array(X_test, dtype="float32") / 255.0
y_test = np.array(y_test)

print("Test:", X_test.shape, y_test.shape)


X_train_flat = X_train.reshape(len(X_train), -1)
X_test_flat  = X_test.reshape(len(X_test), -1)

knn = KNeighborsClassifier(n_neighbors=2)
knn.fit(X_train_flat, y_train)


y_pred = knn.predict(X_test_flat)
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)


plt.figure(figsize=(12, 8))
for i in range(12):
    idx = np.random.randint(0, len(X_test))
    img = X_test[idx]
    true_label = class_names[y_test[idx]]
    pred_label = class_names[y_pred[idx]]

    plt.subplot(3, 4, i+1)
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"ẢNH THỰC TẾ:{true_label}\nẢNH DỰ ĐOÁN:{pred_label}", fontsize=8)

plt.tight_layout()


#ma trận nhầm lẫn
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap="Blues", xticks_rotation=45, ax=plt.gca(), colorbar=True)
plt.title("Ma trận nhầm lẫn")
plt.show()


