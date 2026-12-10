# Plan d'article (format « framework »)

Titre de travail : *SymPrior-ViT : guider l'attention des Vision Transformers par des connaissances symptomatiques explicites pour un diagnostic des maladies des plantes efficace et robuste*

1. **Introduction.** Le coût des ViT en edge ; l'effondrement PV → terrain ; l'idée que le phytopathologiste sait où regarder. Contributions : (C1) le framework (base de connaissances → compilateur d'a priori → 3 modes d'injection → explication par règle) ; (C2) un protocole rigoureux (hold-out scellé, contrôle aléatoire, baseline de fond) ; (C3) une analyse de quand et pourquoi la forme aide, et quand l'a priori échoue (H3).
2. **Travaux liés.** Voir `etat_de_l_art.md`.
3. **Méthode.** 3.1 Base de connaissances symptomatiques (tableau des règles + sources). 3.2 Compilateur d'a priori (équations de couleur, opérateurs de forme, agrégation par patch). 3.3 Injection : hard top-k, biais log-a priori, porte apprise, une règle par tête. 3.4 Explication : la règle qui a « tiré ». 3.5 Coût (MACs analytiques + coût CPU des a priori).
4. **Protocole.** Données, splits, pré-inscription, métriques, bootstrap apparié.
5. **Résultats.** T1 : précision / MACs / latence (H1). T2 : OOD PlantDoc (H2). T3 : ablation couleur / forme / couleur×forme. Fig. : attention dans la lésion. T4 : cas d'échec (H3).
6. **Discussion.** Ce que l'a priori apporte vs suppression de fond ; limites (échelle drone, règles manuelles) ; perspectives (règles apprises, VLM).
7. **Conclusion.**

Revues cibles : Computers and Electronics in Agriculture ; Smart Agricultural Technology ; Plant Phenomics ; ou atelier CVPPA (ICCV/ECCV).
