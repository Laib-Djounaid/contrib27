# Pré-inscription — Contribution 27 (attention guidée par connaissances symptomatiques)

Brouillon. Les champs « À COMPLÉTER » bloquent `scripts/lock_prereg.py`.

## 1. Question
Un a priori symptomatique explicite (couleur + forme), calculé sans apprentissage, peut-il guider la sélection de tokens ou l'attention d'un ViT : (a) pour réduire le calcul à précision égale, et (b) pour améliorer la robustesse hors domaine ?

## 2. Contribution et hypothèses
**Contribution 1 (framework, indépendante des résultats).** Une chaîne ouverte et modulaire : base de règles symptomatiques → compilateur d'a priori sans apprentissage (la couleur est calculée sur GPU) → 4 modes d'injection dans un ViT → explication et coût. On n'exige pas que chaque module gagne. On rapporte où chacun aide et où il échoue.
**Contribution 2 (efficacité, méthode principale = a priori couleur).**
- **H1 (principale).** À calcul égal, `hard_colour` donne une précision PV val supérieure à celle de `random` et de la **résolution réduite** (`lowres`). Test aux deux budgets annoncés : keep 0,5 (vs `random50`, `lowres160`) et keep 0,3 (vs `random30`, `lowres128`). Critère : IC bootstrap apparié à 95 % > 0. On s'attend à un écart plus grand à 0,3 qu'à 0,5.
- **H1b.** La latence bout-en-bout (a priori GPU compris) de `hard_colour` est ≤ 0,6 × celle de `vit` (batch 1), et son débit (batch 64) est ≥ 1,6 ×.
- **H1c (plug-and-play).** Sans réentraînement, appliquée au `vit` entraîné, la sélection par couleur bat la sélection aléatoire à keep 0,3 et 0,5 (`scripts/sweep.py`).
- **H1d (comparaison).** On rapporte, sans hypothèse directionnelle, la position de `hard_colour` sur la courbe précision/GMACs par rapport à ToMe (`tome16` et ToMe sans réentraînement r ∈ {4, 8, 13, 16}) et à EViT.
**Contribution 3 (robustesse et limites).**
- **H2.** Sur les hold-out terrain scellés (PlantDoc, PlantSeg val+test), `soft_colour` ou `hard_colour` ≥ `vit` − 1 point à calcul moindre. Une amélioration (IC > 0) serait un résultat bonus, non requis. On compare aussi à `bgmask`.
- **H3.** Sur les classes sans lésion brune (oïdium, mosaïque, TYLCV), la perte de `soft_colour` par rapport à `vit` est plus faible que celle de `hard_colour`.
- **H4.** Sur ces mêmes classes, `soft_anom` > `soft_colour`.
- **H5 (secondaire).** Le signe de Δ(`hard_colour` − `random50`) est le même sur DeiT-Ti, DeiT-S et ViT-Ti AugReg.
- **Exploratoire.** Forme seule, couleur × forme, une règle par tête, porte apprise ; part de l'attention dans la lésion ; règle dominante par maladie.
**Portée annoncée** (là où l'on s'attend à ce que la méthode soit utile) : budget de calcul serré (keep ≤ 0,3), lésions brunes discrètes, images centrées sur la feuille.

## 3. Données et splits
Voir `data/DATASETS.md`. PV 85/15 (seed 0) ; la sélection des modèles et du nombre d'époques se fait sur PV val uniquement. Les hold-out sont PlantDoc test (236 images, mappé) et PlantSeg val+test (584 images de 21 maladies présentes dans PV), ouverts **une seule fois**.
Déduplication PlantDoc train/test : À COMPLÉTER (méthode + nombre d'images retirées).

### 3bis. Développement des a priori (fait AVANT verrouillage, sur PlantSeg *train* uniquement)
Diagnostic sans apprentissage (`scripts/prior_quality.py`, 1268 images PlantSeg « Training »). PlantSeg val+test (584 images) n'a jamais été regardé.
- v1 (segmentation de feuille + ExG) : rappel de la lésion en gardant 50 % des patches = 59,2 % (hasard 50 %).
- v2 (retenue) : couleur « non verte saturée » continue, sans segmentation de feuille ; lésions = pixels non verts près du tissu vert : **65,1 %** (couleur), 65,5 % (couleur × forme), 52,8 % (anomalie).
- Les règles de forme sont **précises mais rares** sur le terrain (masse dans la lésion : cercle 64 %, anneaux 57 %, pour un hasard à 43 %) ; leur couverture est proche du hasard.
- Variantes testées puis écartées (sur 400 images dev) : texture (Laplacien) +1–2 points, non retenue car ce n'est pas une règle symptomatique ; lissage spatial (moins bon).
Seuils figés après cette étape : voir `kb/symptom_rules.yaml` et `DEFAULT_KB` dans `src/c27/priors.py`.

## 4. Modèles et runs
`configs/plan_reduit.yaml` : 20 runs × 2 graines (dont `lowres160/128`, `random30/50`, `evit50`, `tome16`), puis le balayage d'évaluation `scripts/sweep.py` (keep ∈ {0,2 ; 0,3 ; 0,4 ; 0,5 ; 0,7}, ToMe r ∈ {4, 8, 13, 16}, résolutions {112, 160, 192}), DeiT-Ti pré-entraîné ImageNet, 15 époques. Hyperparamètres identiques pour tous les runs. Les seuils de la base de connaissances (`kb/symptom_rules.yaml`) sont figés.

## 5. Métriques
Précision top-1, macro-F1, GMACs analytiques, latence (médiane et p95, batch 1), coût CPU du calcul des priors, part d'attention dans la lésion. La comparaison principale est la différence de précision appariée image par image (moyenne sur les graines), avec un bootstrap de 2000 tirages.

## 6. Règles de décision
Une hypothèse est confirmée si l'IC à 95 % exclut 0 dans le sens prédit. Tous les runs sont rapportés, y compris les échecs. Aucune nouvelle variante n'est ajoutée après l'ouverture du hold-out.

## 7. Matériel
GPU de la faculté : À COMPLÉTER (modèle, VRAM, versions torch/timm/CUDA).
