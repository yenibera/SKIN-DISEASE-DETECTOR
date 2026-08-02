import json, numpy as np, tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class_names = json.load(open("models/class_names.json"))
model = tf.keras.models.load_model("models/skin_disease_model.keras")

test_ds = tf.keras.utils.image_dataset_from_directory(
    "data/processed/test", image_size=(160, 160), batch_size=32,
    label_mode="categorical", shuffle=False)

y_true, y_pred = [], []
for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png")
print("\nConfusion matrix saved to models/confusion_matrix.png")