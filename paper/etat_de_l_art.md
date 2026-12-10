# État de l'art — positionnement de la contribution 27

## 1. Sélection de tokens et attention parcimonieuse (vision générale)
- **Méthodes apprises** : DynamicViT (score MLP + Gumbel), EViT (garde les tokens les plus regardés par CLS et fusionne les autres), ATS (échantillonnage adaptatif sans réentraînement), ToMe (fusion par similarité, sans entraînement), BiFormer (routage bi-niveau). Elles apprennent quoi garder **à partir des données**, sans connaissance du domaine. Quand le domaine change (fond de terrain, éclairage), le score appris se trompe aussi.
- **Attention guidée par un a priori externe** : EG-ViT (regard d'experts radiologues pour masquer les patches), PrATo (a priori anatomique en médical, ID à vérifier), BAViT (élagage par masque). C'est la famille dont on hérite, mais elle est appliquée à la médecine, pas aux plantes.

## 2. ViT pour les maladies des plantes (ce qui existe)
| Travail | Ce qu'il fait | Limite pour notre question |
|---|---|---|
| Lite-RGA-GTNet (Sci. Rep. 2025) | ExG comme **canal d'entrée** ; élagage par score linéaire **appris** (top-k, taux 0.25/0.20/0.15) | a priori non utilisé pour guider l'attention ; l'élagage baisse la précision (93.24 → 93.01 %) pour 1.88 → 1.52 GFLOPs ; split aléatoire sur des données privées ; incohérence AUC (fig. 0.780 vs texte 0.980) |
| KBTNet (Front. Plant Sci. 2026) | routage BiFormer appris | images GAN dans le test ; split aléatoire 3:1:1 ; baseline ViT faible (58.98 %) ; pas de test hors domaine |
| PeerJ CS-3544 | patches multi-échelles fixes | pas de sélection guidée |
| Hybrides CNN+ViT (MobileViT, DE-HVT…) | efficacité par l'architecture | aucun a priori symptomatique |
| PlantVLM-Edge (arXiv 2611.03557) | framework LoRA + quantification sur Jetson | seulement intra-domaine ; nous en reprenons le **format** « framework + latence edge » |

## 3. Robustesse PlantVillage → terrain
Il y a un biais de fond dans PlantVillage (Noyan 2022). La chute de PV vers PlantDoc est bien documentée (MoE PV→PlantDoc 2025 ; classes communes, arXiv 2611.16373). Les solutions publiées sont l'augmentation (Enhanced-RICAP), les mélanges d'experts et les grands modèles. Aucune ne contraint l'attention avec la connaissance des symptômes.

## 4. Lacune (gap 27)
Aucun travail trouvé (recherches Bohrium + lecture des articles ci-dessus, déc. 2026) n'utilise un **a priori symptomatique explicite**, c'est-à-dire des règles de couleur et de **forme** de lésion issues de la phytopathologie et calculées sans apprentissage, pour **guider la sélection de tokens ou l'attention d'un ViT** en pathologie végétale. Aucun ne l'évalue non plus avec : (i) un contrôle « keep aléatoire » au même taux, (ii) une baseline « suppression de fond », (iii) un hold-out terrain scellé, (iv) une mesure d'attention dans la lésion.

## 5. Risques de positionnement à traiter dans l'article
- Si `bgmask` ≈ notre méthode, le gain vient de la suppression du fond et non des symptômes. Il faut le dire et le montrer.
- Si `random50` ≈ `hard_cs`, l'a priori n'apporte rien au-delà de la réduction du nombre de tokens.
- Les règles de forme sont pensées pour l'échelle feuille et seront moins valides à l'échelle drone (perspective).
