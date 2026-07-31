import argparse, json, numpy as np, tensorflow as tf

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
args = parser.parse_args()

class_names = json.load(open("models/class_names.json"))
model = tf.keras.models.load_model("models/skin_disease_model.keras")

img = tf.keras.utils.load_img(args.image, target_size=(224, 224))
arr = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)

preds = model.predict(arr, verbose=0)[0]
ranked = sorted(zip(class_names, preds), key=lambda x: x[1], reverse=True)

for cls, prob in ranked:
    print(f"{cls:25s} {prob*100:.1f}%")

print(f"\nTop prediction: {ranked[0][0]} ({ranked[0][1]*100:.1f}%)")
print("NOTE: Not a medical diagnosis. Consult a dermatologist.")