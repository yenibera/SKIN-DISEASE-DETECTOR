import os, shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RAW_DIR = "data/raw"
IMAGE_DIRS = [f"{RAW_DIR}/HAM10000_images_part_1", f"{RAW_DIR}/HAM10000_images_part_2"]
OUTPUT_DIR = "data/processed"

LABEL_MAP = {
    "akiec": "actinic_keratoses", "bcc": "basal_cell_carcinoma",
    "bkl": "benign_keratosis", "df": "dermatofibroma",
    "mel": "melanoma", "nv": "melanocytic_nevi", "vasc": "vascular_lesion"
}

def find_image(image_id):
    for d in IMAGE_DIRS:
        p = f"{d}/{image_id}.jpg"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(image_id)

df = pd.read_csv(f"{RAW_DIR}/HAM10000_metadata.csv")
df["label"] = df["dx"].map(LABEL_MAP)
df = df.dropna(subset=["label"])

train_df, temp_df = train_test_split(df, train_size=0.7, stratify=df["label"], random_state=42)
val_df, test_df = train_test_split(temp_df, train_size=0.5, stratify=temp_df["label"], random_state=42)

for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=split_name):
        dest_dir = f"{OUTPUT_DIR}/{split_name}/{row['label']}"
        os.makedirs(dest_dir, exist_ok=True)
        shutil.copy2(find_image(row["image_id"]), f"{dest_dir}/{row['image_id']}.jpg")

print("Done! Data organized in data/processed/")