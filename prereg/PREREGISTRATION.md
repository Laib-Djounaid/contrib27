# Pré-inscription — Contribution 27 (attention guidée par connaissances symptomatiques)

Brouillon. Les champs « À COMPLÉTER » bloquent `scripts/lock_prereg.py`.

## 1. Question
Un a priori symptomatique explicite (couleur + forme), calculé sans apprentissage, peut-il guider la sélection de tokens ou l'attention d'un ViT : (a) pour réduire le calcul à précision égale, et (b) pour améliorer la robustesse hors domaine ?

## 2. Hypothèses (H1–H3 sont confirmatoires ; le reste est exploratoire)
- **H1 (calcul).** `hard_cs` à keep = 0.5 atteint une précision val PV ≥ `vit` − 1 point avec ≈ 2× moins de MACs, et bat `random50` (IC bootstrap apparié à 95 % de la différence > 0).
- **H2 (robustesse).** Sur PlantDoc test (scellé), `soft_cs` ou `hard_cs` > `vit` (IC > 0). Ils doivent aussi être ≥ `bgmask`, sinon le gain n'est que de la suppression de fond.
- **H3 (échec contrôlé).** Sur les classes où la règle échoue (oïdium, mosaïque), la perte de `soft_cs` par rapport à `vit` est plus faible que celle de `hard_cs`.
- **H4 (anomalie).** Sur les classes sans lésion brune (oïdium, mosaïque), `soft_anom` > `soft_colour` (IC > 0) : l'anomalie de couleur propre à la feuille voit ce que la règle « non vert » ne voit pas.
- Exploratoire : couleur vs forme vs couleur×forme ; anomalie vs règle couleur sur toutes les classes ; `gate_cs` ; `perhead` ; part d'attention dans la lésion (PlantSeg).

## 3. Données et splits
Voir `data/DATASETS.md`. PV 85/15 (seed 0) ; la sélection des modèles et du nombre d'époques se fait sur PV val uniquement. Le hold-out est PlantDoc test, mappé, ouvert **une seule fois**.
Déduplication PlantDoc train/test : À COMPLÉTER (méthode + nombre d'images retirées).

## 4. Modèles et runs
`configs/plan_reduit.yaml` : 15 runs × 2 graines, DeiT-Ti pré-entraîné ImageNet, 15 époques. Hyperparamètres identiques pour tous les runs. Les seuils de la base de connaissances (`kb/symptom_rules.yaml`) sont figés.

## 5. Métriques
Précision top-1, macro-F1, GMACs analytiques, latence (médiane et p95, batch 1), coût CPU du calcul des priors, part d'attention dans la lésion. La comparaison principale est la différence de précision appariée image par image (moyenne sur les graines), avec un bootstrap de 2000 tirages.

## 6. Règles de décision
Une hypothèse est confirmée si l'IC à 95 % exclut 0 dans le sens prédit. Tous les runs sont rapportés, y compris les échecs. Aucune nouvelle variante n'est ajoutée après l'ouverture du hold-out.

## 7. Matériel
GPU de la faculté : À COMPLÉTER (modèle, VRAM, versions torch/timm/CUDA).
