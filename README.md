# Contrib27 — ViT guidé par connaissances symptomatiques

Note de cadrage pour l'encadrante : `docs/Pour l'encadrante.md`. Positionnement : `paper/etat_de_l_art.md`.

## Structure
```
configs/   base.yaml, plan_reduit.yaml (12 runs x 2 graines), smoke.yaml
kb/        symptom_rules.yaml   règles couleur/forme (sources à compléter)
src/c27/   priors.py (compilateur d'a priori) · model.py (injection dans DeiT) · data.py · train.py · evaluate.py · flops.py
scripts/   download_data.py · build_splits.py · run_plan.py · aggregate.py · lock_prereg.py
tests/     smoke_test.py        test CPU sur images synthétiques (sans téléchargement)
prereg/    PREREGISTRATION.md   à compléter puis verrouiller AVANT d'ouvrir PlantDoc test
data/      DATASETS.md (DOI, licences) · raw/ · splits/
paper/     etat_de_l_art.md · references.bib · plan_article.md
```

## Sur le PC de la fac (toutes les commandes depuis le dossier Contrib27)
```bash
# 0. Environnement (adapter cu121/cu124 à la version CUDA : nvidia-smi)
python -m venv .venv && source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 1. Vérifier que tout tourne (2-10 min, CPU ou GPU)
python tests/smoke_test.py                                # doit finir par "SMOKE TEST OK"

# 2. Splits
# les images sont déjà dans data/raw/ (incluses dans le dépôt) ; download_data.py ne sert que si data/raw est vide
python scripts/build_splits.py                            # lire la liste des dossiers PlantDoc non mappés

# 3. Runs de développement (validation PlantVillage uniquement). Reprise automatique si interrompu.
python scripts/run_plan.py --config configs/plan_reduit.yaml
python scripts/aggregate.py --split val                   # -> results/summary_val.md

# 4. Compléter prereg/PREREGISTRATION.md, puis verrouiller (irréversible)
python scripts/lock_prereg.py                             # puis commit/tag ou dépôt OSF du fichier + LOCK

# 5. Ouverture UNIQUE du hold-out terrain
python scripts/run_plan.py --config configs/plan_reduit.yaml --sealed
python scripts/aggregate.py --split sealed                # PlantDoc   -> results/summary_sealed.md
python scripts/aggregate.py --split sealed_plantseg       # PlantSeg   -> results/summary_sealed_plantseg.md
```
Si la mémoire GPU manque, mettre `batch_size: 64` dans `configs/base.yaml` (avant le verrouillage).
Pour un seul run : `PYTHONPATH=src python -m c27.train --config configs/plan_reduit.yaml --run hard_cs --seed 0`.

## Cartes thermiques (figures de l'article)
```bash
python scripts/make_heatmaps.py --ckpts results/vit_s0/best.pt results/soft_cs_s0/best.pt results/soft_anom_s0/best.pt results/hard_cs_s0/best.pt --csv data/splits/plantseg.csv --n 16 --out figures/heatmaps
```
Chaque ligne montre : l'image, la lésion annotée (PlantSeg), l'a priori avec la règle dominante, puis l'attention de chaque modèle (attention rollout). Pour les modèles à sélection dure, ce sont les patches gardés. Le script affiche aussi la part moyenne d'attention dans la lésion.

## Règles du protocole
- La sélection (époques, λ, seuils) se fait sur `val.csv` uniquement. `plantdoc_test.csv` est refusé tant que `prereg/LOCK` n'existe pas, et chaque ouverture est journalisée.
- Tous les runs sont rapportés, y compris les échecs (`random50` et `bgmask` sont des contrôles essentiels).
- Pour la latence de l'article, mesurer sur la cible edge (Jetson) avec `python -m c27.evaluate --ckpt ... --latency` ; le PC de la fac donne une latence GPU de bureau.
