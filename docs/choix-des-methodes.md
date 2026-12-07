# Choix des méthodes : 4 méthodes, une par famille

**Script :** `src/models/comparaison_4_modeles.py` (environ 90 secondes).
**Résultats :** `reports/resultats/04.8-*` et `reports/figures/04.8_*.png`.

## 1. Pourquoi 4 méthodes, une par famille

Un premier tour large (`src/models/essai_modeles.py`) avait essayé 10 modèles. Plusieurs étaient des
**variantes d'une même méthode** (Ridge et Lasso pour la régression linéaire, XGBoost pour le
boosting…). Pour une comparaison claire, on garde **la méthode principale de chaque grande famille** :

| Méthode | Famille | Principe | Réglage utilisé | Appui |
|---|---|---|---|---|
| Régression linéaire | linéaire | le prix est une somme pondérée des variables ; les poids donnent la plus petite erreur sur le train | aucun | articles [2] et [3] |
| Random Forest | arbres, bagging | 300 arbres indépendants, chacun appris sur un échantillon différent ; on fait la moyenne | 300 arbres, le reste par défaut | articles [2] et [3] (2ᵉ dans les deux) |
| LightGBM | arbres, boosting | des arbres construits en série, chacun corrige les erreurs des précédents ; on fait la somme | par défaut (100 arbres, taux d'apprentissage 0,1) | meilleur modèle de l'article [2] |
| **SVR (noyau RBF)** | **noyau (SVM)** | le prix d'une voiture vient de sa ressemblance avec les voitures du train : des voitures proches ont des prix proches | par défaut (C = 1, ε = 0,1) | **mon choix personnel** |

**Méthodes écartées :**
- **Ridge et Lasso :** des variantes de la régression linéaire. Dans [2], les trois ont la même MAE
  avant l'ajout des équipements.
- **XGBoost et Gradient Boosting de scikit-learn :** même famille que LightGBM. Dans [2], le seul article
  qui teste les deux, LightGBM est devant XGBoost.
- **Arbre de décision seul :** c'est la brique de base de Random Forest, moins bon que lui dans [3].
- **KNN :** aucun des articles ne l'utilise.

Les deux sources Kaggle (Khlifi et Zayani) ne proposent **aucun modèle** : leurs pages Kaggle n'ont
ni code ni discussion. Le choix des méthodes repose donc sur les 3 articles de
[`bibliographie.md`](bibliographie.md).

## 2. Le SVR : mon choix personnel

**Aucun des trois articles ne teste le SVR.** La revue [1] le cite seulement parmi les méthodes du
domaine. Je l'ai ajouté moi-même, pour deux raisons :

1. **Couvrir une quatrième famille.** Les trois autres méthodes viennent des articles et couvrent les
   familles linéaire et arbres. Le SVR représente les méthodes à noyau, une approche différente : il ne
   découpe pas les données comme un arbre, il compare chaque voiture aux voitures connues.
2. **Nos données lui conviennent.**
   - Le SVR a besoin de variables à la même échelle. Notre Pipeline les standardise déjà.
   - Il devient lent sur de très gros jeux. Le nôtre est de taille moyenne : 4 647 annonces
     d'entraînement, appris en environ une seconde.

Le résultat : **le SVR est le meilleur des quatre** sur nos données.

## 3. Protocole, le même pour les 4

```python
Pipeline([("prep",   construire_preprocesseur()),    # src/features/pipeline.py, ajusté sur le train
          ("modele", avec_cible_log(<modèle>))])     # apprend log(prix), prédit en TND
```

- Appris sur le **train** (4 647 annonces), mesuré sur la **validation** (1 549), en dinars.
- Réglages **par défaut** : le réglage fin et le score sur le **test** sont pour l'étape 05.
- `src/models/commun.py` **refuse de charger le test** : aucun script de cette étape ne peut le lire.

## 4. Résultats sur la validation

| Modèle | MAE (TND) | vs B1 | MedAE | RMSE | R² | MAPE |
|---|---|---|---|---|---|---|
| B0 : prix médian | 25 710 | +57 % | 15 500 | 46 349 | −0,070 | 63,0 % |
| B1 : médiane marque × âge | 16 384 | — | 8 200 | 33 798 | 0,431 | 38,7 % |
| Régression linéaire | 12 468 | −24 % | 4 970 | 28 262 | 0,602 | 27,9 % |
| Random Forest | 12 199 | −26 % | 5 217 | 28 671 | 0,591 | 29,0 % |
| LightGBM | 11 903 | −27 % | 4 969 | 28 814 | 0,587 | 28,6 % |
| **SVR (RBF)** | **11 261** | **−31 %** | **4 556** | 29 994 | 0,552 | **25,9 %** |

**Objectif (étape 01) :** MAE au moins 30 % sous B1, soit ≤ 11 469 TND. Seul le SVR l'atteint.

## 5. Est-ce que l'avance du SVR est réelle ?

Trois vérifications indépendantes :

1. **Validation croisée à 5 plis, dans le train** (la validation n'est pas utilisée) :

   | Modèle | MAE moyenne | ± écart-type | Plis gagnés |
   |---|---|---|---|
   | **SVR** | **11 105** | 1 012 | **5 / 5** |
   | LightGBM | 11 979 | 917 | 0 / 5 |
   | Random Forest | 12 056 | 791 | 0 / 5 |
   | Régression linéaire | 12 289 | 993 | 0 / 5 |
   | B1 | 16 201 | 1 008 | — |

   Même classement que sur la validation.

2. **Bootstrap apparié** (10 000 tirages des 1 549 annonces de validation, avec un test de Wilcoxon) :

   | Comparaison | Écart de MAE | Intervalle à 95 % | Verdict |
   |---|---|---|---|
   | SVR vs LightGBM | −641 TND | [−1 127 ; −141] | écart net |
   | SVR vs Random Forest | −938 TND | [−1 439 ; −403] | écart net |
   | SVR vs régression linéaire | −1 207 TND | [−1 835 ; −514] | écart net |

   Les trois autres méthodes ne se séparent pas entre elles (leurs intervalles contiennent 0).

3. **29 contrôles automatiques** (intégrité des données, métriques recalculées à la main en NumPy,
   déterminisme, autres graines aléatoires…) : **29 / 29 réussis**.

## 6. Surapprentissage

| Modèle | MAE train | MAE validation | Écart |
|---|---|---|---|
| Régression linéaire | 11 651 | 12 468 | 817 |
| LightGBM | 8 979 | 11 903 | 2 924 |
| SVR | 7 538 | 11 261 | 3 723 |
| Random Forest | 5 014 | 12 199 | 7 185 |

Random Forest apprend presque par cœur le train (arbres très profonds) : c'est celui qui surapprend le
plus. Les courbes de complexité sont dans `reports/figures/04.8_courbes_complexite.png`.

![Courbes de complexité](../reports/figures/04.8_courbes_complexite.png)

## 7. Ce qui reste pour l'étape 05

- Régler les hyperparamètres du SVR et de LightGBM (GridSearchCV dans le train + validation).
- Mesurer le modèle final **une seule fois sur le test**.
- Le RMSE et le R² restent modestes (R² ≈ 0,55-0,60) : quelques voitures très chères (au-delà de
  300 000 TND) pèsent lourd dans ces deux métriques. L'objectif R² ≥ 0,80 n'est atteint par aucune
  méthode pour l'instant.
