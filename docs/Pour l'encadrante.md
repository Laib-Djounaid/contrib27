# Contribution 2 de thèse — Attention guidée par connaissances symptomatiques

*Note de cadrage, décembre 2026*

## En une phrase
On veut apprendre à un Vision Transformer à **regarder là où un phytopathologiste regarderait**. Pour cela, on lui fournit avant tout apprentissage une carte des zones suspectes, calculée à partir de règles connues sur la couleur et la forme des lésions. Le but est d'obtenir un modèle **plus léger** (moins de calcul, embarquable) et **plus robuste** quand on passe des images de laboratoire aux images de terrain.

## 1. Le problème
1. **Les ViT coûtent cher.** Ils traitent tous les patches de l'image avec le même effort, alors qu'une lésion occupe souvent moins de 20 % de la feuille. Sur un smartphone ou un drone, c'est du calcul gaspillé.
2. **Les modèles s'effondrent sur le terrain.** Un modèle entraîné sur PlantVillage (feuilles isolées sur fond uniforme) perd une grande partie de sa précision sur des photos réelles (PlantDoc). Il apprend en partie le fond et le contexte au lieu des symptômes.
3. **La connaissance experte n'est pas utilisée.** La phytopathologie décrit les symptômes depuis longtemps : taches en losange de la pyriculariose, anneaux concentriques de l'alternariose, lésions anguleuses limitées par les nervures des bactérioses. Les réseaux actuels réapprennent tout à partir des pixels.

## 2. Les lacunes de recherche (ce qui manque dans la littérature)
- **L1 : pas d'a priori explicite en plantes.** Les méthodes qui réduisent les tokens d'un ViT (DynamicViT, EViT, ToMe, ATS, BiFormer) **apprennent** quoi garder. Les rares travaux en plantes qui s'en approchent n'utilisent pas la connaissance du domaine pour guider l'attention :
  - Lite-RGA-GTNet (2025) ajoute un indice de végétation comme simple canal d'entrée, puis élague avec un score appris ;
  - KBTNet (2026) utilise un routage appris.
  Guider l'attention par un a priori externe existe en imagerie médicale (EG-ViT, avec le regard des radiologues), mais **pas en pathologie végétale**.
- **L2 : la forme des lésions est ignorée.** Les quelques indices « faits main » utilisés en plantes portent sur la couleur. Aucun travail trouvé n'encode la **forme** (fuseau, cercle, angle, anneaux) comme guide d'attention.
- **L3 : des évaluations trop optimistes.**
  - Les travaux proches utilisent des splits aléatoires, parfois des images générées par GAN dans le test, et aucun test hors domaine.
  - Ils n'ont ni contrôle « garder des patches au hasard » ni baseline « simple suppression du fond ». On ne sait donc pas si leurs gains viennent vraiment du guidage.
- **L4 : on ne sait pas quand l'a priori trompe le modèle.** Certaines maladies n'ont pas de lésion nette : oïdium (feutrage blanc diffus), mosaïques virales. Personne n'a étudié comment un a priori qui se trompe dégrade le modèle, ni comment le rendre sûr.

## 3. Le but de l'étude
Proposer et évaluer rigoureusement un **framework** en quatre étapes.

```
Base de règles symptomatiques   ->   Compilateur d'a priori   ->   Injection dans le ViT     ->   Explication
(couleur, fuseau, cercle,            (cartes 14x14 par règle,      (sélection dure top-k /          (quelle règle a
 angle, anneaux ; sources)            sans apprentissage, CPU)      biais doux / porte apprise /      orienté la décision)
                                                                    une règle par tête)
```

### Questions de recherche
- **QR1 (efficacité, question principale).** À calcul égal, la sélection guidée par la couleur fait-elle mieux que le hasard, qu'une **simple réduction de la résolution** et que ToMe, la méthode de référence de fusion de tokens ? On répond par une **courbe précision/calcul** et une latence bout-en-bout (a priori compris, calculé sur GPU).
- **QR2 (robustesse).** L'a priori améliore-t-il la précision sur des images de terrain jamais vues (PlantDoc), au-delà d'une simple suppression du fond ?
- **QR3 (sûreté).** Quand la règle échoue (oïdium, mosaïque), une injection « douce » protège-t-elle mieux qu'une sélection « dure » ?
- **QR5 (règle ou anomalie).** Vaut-il mieux une règle experte (« tissu non vert ») ou une anomalie de couleur calculée par rapport à la feuille elle-même ? La seconde voit aussi le vert pâle des mosaïques et le blanc de l'oïdium.
- **QR4 (couleur ou forme).** La forme apporte-t-elle quelque chose en plus de la couleur ? Ablation : aucune / couleur / forme / couleur×forme / appris.

## 4. Ce que la thèse y gagne (contributions attendues)
1. **Un framework réutilisable** de connaissances symptomatiques vers l'attention : la base de règles est séparée du modèle, donc on peut ajouter des règles ou des cultures sans changer l'architecture.
2. **Un protocole d'évaluation rigoureux**, qui fait le lien avec ma 1ʳᵉ contribution (fuites d'évaluation) :
   - hold-out terrain scellé et ouvert une seule fois ;
   - pré-inscription des hypothèses ;
   - contrôle aléatoire et baseline de suppression du fond ;
   - intervalles de confiance appariés.
3. **Une analyse explicative** : quelle part de l'attention tombe réellement dans la lésion (masques PlantSeg), et quelle règle s'active pour quelle maladie.
4. **Une mesure du coût en conditions embarquées** : MACs, latence médiane et p95, et coût CPU des a priori.

Format visé : article « framework », dans *Computers and Electronics in Agriculture*, *Smart Agricultural Technology* ou *Plant Phenomics*, ou au workshop CVPPA (ICCV/ECCV).

## 5. Ce qui est prêt et ce qu'il reste à faire
**Prêt** (dossier `Contrib27/`) :
- le code complet : compilateur d'a priori, 7 modes d'injection et baselines, entraînement, évaluation, agrégation statistique ;
- les configurations ;
- le brouillon de pré-inscription ;
- l'état de l'art et la bibliographie.

**Calcul nécessaire :** 15 configurations × 2 graines sur DeiT-Tiny, soit environ **18 à 30 heures de GPU** (une RTX 3060 à 3090 suffit). C'est un budget modeste.

| Étape | Durée | Livrable |
|---|---|---|
| 1. Téléchargement des données, splits, compléter les sources des règles | 1 semaine | splits + base de règles sourcée |
| 2. Runs sur la validation PlantVillage | 1–2 semaines | tableau efficacité (QR1) + ablation (QR4) |
| 3. Verrouillage de la pré-inscription, puis ouverture unique du test terrain | 1 jour | résultats QR2, QR3 |
| 4. Analyse d'attention (PlantSeg) + latence | 1 semaine | figures explicatives |
| 5. Rédaction | 3–4 semaines | soumission |

## 6. Risques, et pourquoi ils ne bloquent pas l'article
| Risque | Parade |
|---|---|
| Le gain vient seulement de la suppression du fond | La baseline `bgmask` est prévue. Si c'est le cas, c'est un **résultat négatif publiable**, utile à la communauté. |
| L'a priori ne fait pas mieux que le hasard | Le contrôle `random50` le dira honnêtement. Le framework et le protocole restent une contribution. |
| Les règles de forme marchent mal sur certaines maladies | C'est ce qu'étudie QR3. On rapporte les cas d'échec. |
| Quelqu'un publie une idée proche entre-temps | Notre originalité tient aussi à la forme et au protocole scellé. Une veille bibliographique est prévue chaque mois. |

## 7. Ce dont j'aurais besoin de votre part
- Votre avis sur les **règles symptomatiques** et leurs **sources** de phytopathologie : un contact agronome serait idéal pour les valider.
- L'accès au **PC GPU de la faculté** pour environ 25 heures.
- Votre accord sur la revue cible.
