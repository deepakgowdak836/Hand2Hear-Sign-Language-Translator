
import random
import shutil
from pathlib import Path

# Folder containing this Python script and all dataset files
BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "train"
VAL_DIR = BASE_DIR / "val"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Find images directly inside New folder
image_files = [
    file for file in BASE_DIR.iterdir()
    if file.is_file()
    and file.suffix.lower() in IMAGE_EXTENSIONS
    and (BASE_DIR / f"{file.stem}.txt").is_file()
]

# Shuffle dataset
random.seed(42)
random.shuffle(image_files)

# Split 80% train and 20% validation
split_index = int(len(image_files) * 0.8)

train_files = image_files[:split_index]
val_files = image_files[split_index:]

# Create train and val folders
TRAIN_DIR.mkdir(exist_ok=True)
VAL_DIR.mkdir(exist_ok=True)

def copy_pairs(files, destination):
    for image in files:
        label = BASE_DIR / f"{image.stem}.txt"

        shutil.copy2(image, destination / image.name)
        shutil.copy2(label, destination / label.name)

# Copy matching images and labels
copy_pairs(train_files, TRAIN_DIR)
copy_pairs(val_files, VAL_DIR)

print("\nDataset split completed successfully!")
print(f"Total matched image-label pairs: {len(image_files)}")
print(f"Train: {len(train_files)} images and labels")
print(f"Validation: {len(val_files)} images and labels")
print(f"Train folder: {TRAIN_DIR}")
print(f"Validation folder: {VAL_DIR}")
