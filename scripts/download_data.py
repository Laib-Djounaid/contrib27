"""Download the public datasets into data/raw/ (git clones). PlantSeg and AgriPath must be fetched by hand (see data/DATASETS.md)."""
import os
import subprocess

RAW = "data/raw"
REPOS = {
    "PlantVillage-Dataset": "https://github.com/spMohanty/PlantVillage-Dataset.git",  # ~1 GB, raw/color used
    "PlantDoc-Dataset": "https://github.com/pratikkayal/PlantDoc-Dataset.git",
}
os.makedirs(RAW, exist_ok=True)
for name, url in REPOS.items():
    dst = os.path.join(RAW, name)
    if os.path.isdir(dst):
        print("already there:", dst); continue
    subprocess.run(["git", "clone", "--depth", "1", url, dst], check=True)
print("\nManual: PlantSeg -> data/raw/PlantSeg (images/ + annotations/), see data/DATASETS.md")
