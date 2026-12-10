# Données

Statut : ✅ identifiant vérifié pendant la préparation · ⚠️ à vérifier avant citation.

| Jeu | Rôle | Accès | Référence / DOI | Licence |
|---|---|---|---|---|
| PlantVillage (color, 38 classes, ~54k) | entraînement + val (sélection) | `scripts/download_data.py` (git) | Hughes & Salathé, arXiv:1511.08060 ✅ ; Mohanty et al. 2016, *Front. Plant Sci.* 7:1419, 10.3389/fpls.2016.01419 ✅ ; dépôt github.com/spMohanty/PlantVillage-Dataset | CC BY-SA 3.0 ✅ |
| PlantDoc (27 classes, ~2.6k, images terrain) | **hold-out scellé** (test) + OOD secondaire (train) | `scripts/download_data.py` (git) | Singh et al., CODS-COMAD 2020, 10.1145/3371158.3371196 ✅ ; github.com/pratikkayal/PlantDoc-Dataset | CC BY 4.0 ✅ (copie aux noms Windows-safe : 93 caractères interdits + 326 noms trop longs raccourcis, voir RENAMED.tsv) |
| PlantSeg v7, sous-ensemble de 1852 images (21 maladies présentes dans PV) | métrique « attention dans la lésion » + **2ᵉ hold-out terrain scellé** | inclus dans `data/raw/PlantSeg/` (voir `Metadata_mapped.csv`) | Wei et al., arXiv:2409.04038 ; Zenodo 10.5281/zenodo.17719108 ✅ | CC BY-NC 4.0 (33 images CC0) ✅ |
| AgriPath-LF16 (optionnel) | 2ᵉ OOD | manuel | arXiv:2603.13354 ⚠️ | ⚠️ |

## Points de protocole
- Correspondance PlantDoc → PlantVillage : table `PD2PV` dans `scripts/build_splits.py` (29 dossiers → classes PV). Le modèle prédit sur 38 classes ; une prédiction hors classes partagées compte comme erreur. Ambiguïté signalée : « bell_pepper leaf spot » → Bacterial_spot. Voir aussi arXiv:2611.16373 (classes communes PV–PlantDoc) ⚠️.
- PlantVillage : fond uniforme et biais connus (Noyan, arXiv:2206.04374 ✅). C'est justement la motivation du test OOD.
- Doublons possibles entre PlantDoc train/test (images web) : lancer une détection de quasi-doublons (pHash) avant le verrouillage et l'écrire dans la pré-inscription.
- `plantdoc_test.csv` ne s'ouvre qu'avec `--sealed`, après `scripts/lock_prereg.py` ; chaque ouverture est journalisée dans `prereg/openings.log`.
