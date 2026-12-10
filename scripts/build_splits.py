"""Build data/splits/*.csv (path,label).

train.csv / val.csv     PlantVillage color, stratified 85/15, seed 0  (model selection: val only)
plantdoc_test.csv       PlantDoc test, labels mapped to PlantVillage names  -> SEALED hold-out
plantdoc_train.csv      PlantDoc train, mapped -> NOT used for selection (reported as secondary OOD)
plantseg_dev.csv        PlantSeg 'Training' split (masks): prior diagnostics, may be inspected freely (never used for accuracy)
plantseg.csv            PlantSeg val+test (path,mask): attention-in-lesion metric of the trained models
plantseg_ood.csv        PlantSeg val+test of PV-matched diseases (field photos) -> SEALED 2nd hold-out
"""
import csv
import os
import random
import re
from collections import defaultdict

RAW, OUT = "data/raw", "data/splits"
PV = os.path.join(RAW, "PlantVillage-Dataset/raw/color")
PD = os.path.join(RAW, "PlantDoc") if os.path.isdir(os.path.join(RAW, "PlantDoc")) else os.path.join(RAW, "PlantDoc-Dataset")  # PlantDoc = Windows-safe copy (see RENAMED.tsv)
IMG = (".jpg", ".jpeg", ".png", ".bmp")

# PlantDoc folder name (lower case) -> PlantVillage class. Ambiguity: PlantDoc "bell_pepper leaf spot" is mapped
# to bacterial spot (only pepper disease in PV); state it in the paper.
PD2PV = {
    "apple scab leaf": "Apple___Apple_scab", "apple leaf": "Apple___healthy", "apple rust leaf": "Apple___Cedar_apple_rust",
    "bell_pepper leaf": "Pepper,_bell___healthy", "bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy", "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "corn rust leaf": "Corn_(maize)___Common_rust_",
    "peach leaf": "Peach___healthy", "potato leaf": "Potato___healthy",
    "potato leaf early blight": "Potato___Early_blight", "potato leaf late blight": "Potato___Late_blight",
    "raspberry leaf": "Raspberry___healthy", "soyabean leaf": "Soybean___healthy", "soybean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew", "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight", "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato leaf": "Tomato___healthy", "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight", "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
}


def imgs(d):
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(IMG))


def write(name, rows, cols=("path", "label")):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    print(f"{name}: {len(rows)}")


def main():
    os.makedirs(OUT, exist_ok=True)
    classes = sorted(d for d in os.listdir(PV) if os.path.isdir(os.path.join(PV, d)))
    open(os.path.join(OUT, "classes.txt"), "w", encoding="utf-8").write("\n".join(classes) + "\n")
    rng, tr, va = random.Random(0), [], []
    for c in classes:
        fs = imgs(os.path.join(PV, c)); rng.shuffle(fs); k = int(0.15 * len(fs))
        va += [(f, c) for f in fs[:k]]; tr += [(f, c) for f in fs[k:]]
    write("train.csv", tr); write("val.csv", va)
    unmatched = defaultdict(int)
    for part in ("train", "test"):
        rows = []
        for d in sorted(os.listdir(os.path.join(PD, part))):
            key = re.sub(r"\s+", " ", d.strip().lower())
            fs = imgs(os.path.join(PD, part, d))
            if key in PD2PV and PD2PV[key] in classes:
                rows += [(f, PD2PV[key]) for f in fs]
            else:
                unmatched[f"{part}/{d}"] += len(fs)
        write(f"plantdoc_{part}.csv", rows)
    if unmatched:
        print("PlantDoc folders not mapped (excluded):", dict(unmatched))
    meta = os.path.join(RAW, "PlantSeg", "Metadata_mapped.csv")  # PlantSeg subset whose disease matches a PV class
    if os.path.exists(meta):
        rows = list(csv.DictReader(open(meta, encoding="utf-8")))
        sp = {"Training": "train", "Validation": "val", "Test": "test"}
        im = lambda r: os.path.join(RAW, "PlantSeg", "images", sp[r["Split"]], r["Name"])
        mk = lambda r: os.path.join(RAW, "PlantSeg", "annotations", sp[r["Split"]], r["Label file"])
        dev = [r for r in rows if r["Split"] == "Training"]; held = [r for r in rows if r["Split"] != "Training"]
        write("plantseg_dev.csv", [(im(r), mk(r), r["pv_class"], r["Disease"]) for r in dev], ("path", "mask", "label", "disease"))  # free to inspect (prior diagnostics)
        write("plantseg.csv", [(im(r), mk(r)) for r in held], ("path", "mask"))                         # lesion metric of trained models
        write("plantseg_ood.csv", [(im(r), r["pv_class"]) for r in held if r["pv_class"] in classes])     # SEALED 2nd field test

if __name__ == "__main__":
    main()
