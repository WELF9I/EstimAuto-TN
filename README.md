# EstimAuto-TN

Prédire le **prix demandé d'une voiture d'occasion en Tunisie, en dinars (TND)**, à partir de ses
caractéristiques (marque, modèle, année, kilométrage, carburant, boîte, puissance…).

Mini-projet de Machine Learning, ITBS Nabeul, 2026-2027. **Régression supervisée**, avec du Machine
Learning classique uniquement (aucun Deep Learning).

## Sommaire

- [Avancement](#avancement)
- [Résultats actuels](#résultats-actuels)
- [Les données, étape par étape](#les-données-étape-par-étape)
- [Structure du dépôt](#structure-du-dépôt)
- [Installation et reproduction](#installation-et-reproduction)
- [Démarche](#démarche)
- [Choix des méthodes](#choix-des-méthodes)
- [Articles scientifiques](#articles-scientifiques)
- [Limites](#limites)
- [Sources et licences](#sources-et-licences)

## Avancement

| # | Étape | État |
|---|---|---|
| 01 | Explorer et choisir : tâche (T, P, E), sources de données, baselines | ✅ fait |
| 02 | Analyser l'existant : 3 articles scientifiques lus et comparés | ✅ fait |
| 03 | Préparer les données : collecte, nettoyage, EDA, découpage 60/20/20, Pipeline | ✅ fait |
| 04 | Concevoir la solution : métriques, baselines, comparaison de 4 méthodes | ✅ fait |
| 05 | Comparer et évaluer : réglage, modèle final, **score unique sur le test** | ⏳ à venir |
| 06 | Déployer : application web, suivi du modèle | ⏳ à venir |

Les dossiers [`models/`](models/) et [`app/`](app/) sont vides pour l'instant : ils recevront le modèle
final (étape 05) et l'application (étape 06).

## Résultats actuels

Ces scores sont mesurés sur le **jeu de validation** (1 549 annonces jamais vues pendant
l'apprentissage). **Ce ne sont pas encore les scores finaux** : le jeu de test n'a pas été utilisé, il
sera évalué une seule fois, à l'étape 05.

| Modèle | Famille | MAE (TND) | vs B1 | MedAE (TND) | MAPE |
|---|---|---|---|---|---|
| B0 : prix médian | baseline | 25 710 | +57 % | 15 500 | 63,0 % |
| B1 : médiane par marque × tranche d'âge | baseline | 16 384 | — | 8 200 | 38,7 % |
| Régression linéaire | linéaire | 12 468 | −24 % | 4 970 | 27,9 % |
| Random Forest (300 arbres) | arbres, bagging | 12 199 | −26 % | 5 217 | 29,0 % |
| LightGBM | arbres, boosting | 11 903 | −27 % | 4 969 | 28,6 % |
| **SVR (noyau RBF)** | **noyau (SVM)** | **11 261** | **−31 %** | **4 556** | **25,9 %** |

- **Objectif fixé à l'étape 01 :** une MAE au moins 30 % plus basse que B1, soit ≤ 11 469 TND. Seul le
  SVR l'atteint pour l'instant.
- **Vérifications :** validation croisée à 5 plis sur le train (SVR premier dans les 5 plis :
  11 105 ± 1 012 TND) et bootstrap apparié (SVR significativement meilleur que chacune des 3 autres
  méthodes). Les 29 contrôles du script passent.
- Détails : [`docs/choix-des-methodes.md`](docs/choix-des-methodes.md) et
  [`reports/resultats/04.8-comparaison-4-modeles.txt`](reports/resultats/04.8-comparaison-4-modeles.txt).

![Comparaison des 4 méthodes](reports/figures/04.8_comparaison_4_modeles.png)

## Les données, étape par étape

Chaque version des données est publiée, pour qu'on puisse suivre le chemin des annonces brutes
jusqu'aux trois jeux d'apprentissage. Le détail est dans [`data/README.md`](data/README.md).

```mermaid
flowchart TD
    A["1. Brut : scraping tayara.tn<br/>6 364 annonces"] --> U
    B["1. Brut : Kaggle Khlifi<br/>6 914 annonces"] --> U
    Z["1. Brut : Kaggle Zayani<br/>5 395 annonces (contrôle seulement)"] --> U
    U["2. Colonnes unifiées<br/>data/raw/unifie/"] --> N
    N["3. Nettoyé et fusionné<br/>scraping + Khlifi : 7 745 annonces"] --> F
    F["4. Variables dérivées<br/>âge, km/an, 9 options extraites du texte"] --> S
    S["5. Découpage 60/20/20"] --> T1["train : 4 647"]
    S --> T2["validation : 1 549"]
    S --> T3["test : 1 549<br/>(mis de côté jusqu'à l'étape 05)"]
```

| Version | Dossier | Script qui la produit |
|---|---|---|
| 1. Données brutes (téléphones masqués) | `data/raw/`, `data/raw/kaggle/` | `src/scraping/tayara_scraper.py`, puis `scripts/masquer_donnees_brutes.py` |
| 2. Brutes, avec des noms de colonnes unifiés | `data/raw/unifie/` | `src/data/unifier_colonnes.py` |
| 3. Nettoyées et fusionnées + journal du nettoyage | `data/clean/` | `src/data/nettoyer.py` |
| 4. Prêtes pour l'apprentissage (variables dérivées) | `data/clean/*_final.csv` | `src/data/variables_derivees.py` |
| 5. Découpées en train / validation / test | `data/clean/split/` | `src/data/decouper.py` |

## Structure du dépôt

```
EstimAuto-TN/
├── data/
│   ├── raw/                      1-2. données brutes (scraping + Kaggle), puis colonnes unifiées
│   └── clean/                    3-5. nettoyées, enrichies, puis découpées en 60/20/20
├── src/
│   ├── scraping/                 collecte des annonces de tayara.tn
│   ├── data/                     unifier → nettoyer → variables dérivées → découper
│   ├── eda/                      analyse exploratoire (sur le train uniquement)
│   ├── features/                 Pipeline de prétraitement (ajusté sur le train uniquement)
│   └── models/                   baselines, descente de gradient, comparaison des modèles
├── scripts/
│   └── masquer_donnees_brutes.py masque les téléphones avant publication
├── reports/
│   ├── figures/                  EDA, courbes de surapprentissage, comparaison des modèles
│   └── resultats/                tous les chiffres produits par les scripts
├── docs/
│   ├── bibliographie.md          les 3 articles scientifiques et pourquoi ils ont été choisis
│   └── choix-des-methodes.md     les 4 méthodes comparées, dont le SVR (choix personnel)
├── models/                       modèle final (étape 05, à venir)
├── app/                          application web (étape 06, à venir)
├── requirements.txt
└── LICENSE
```

## Installation et reproduction

Python 3.12.

```bash
git clone https://github.com/WELF9I/EstimAuto-TN.git
cd EstimAuto-TN
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Tous les scripts se lancent **depuis la racine du dépôt**, dans cet ordre :

```bash
# Étape 03 : préparation (les fichiers produits sont déjà dans data/)
python src/data/unifier_colonnes.py       # 2. colonnes unifiées
python src/data/nettoyer.py               # 3. nettoyage + journal
python src/data/variables_derivees.py     # 4. variables dérivées
python src/data/decouper.py               # 5. découpage 60/20/20 (random_state = 0)
python src/eda/eda.py                     # EDA sur le train
python src/features/verifier_pipeline.py  # contrôle du Pipeline

# Étape 04 : conception et comparaison (lisent uniquement train.csv et validation.csv)
python src/models/b0_b1_baselines.py      # baselines B0 et B1
python src/models/descente_gradient.py    # descente de gradient écrite à la main
python src/models/essai_modeles.py        # premier tour large : 10 modèles
python src/models/surapprentissage.py     # courbes de surapprentissage
python src/models/hybrides_variantes.py   # variantes : classification par tranche de prix, K-Means
python src/models/comparaison_4_modeles.py  # comparaison finale des 4 méthodes (~90 s)
```

> **À savoir :** relancer `nettoyer.py` sur les fichiers bruts publiés donne 7 693 annonces au lieu
> de 7 745, parce que des numéros de téléphone ont été masqués dans les colonnes de prix et de
> kilométrage avant publication (voir [`data/README.md`](data/README.md)). Les fichiers de
> `data/clean/` publiés sont ceux qui ont réellement servi : les scripts de l'étape 04 redonnent
> exactement les résultats ci-dessus.

## Démarche

- **(T, P, E) :** T = prédire le prix en TND ; P = **MAE en dinars** (avec MedAE, RMSE, R², MAPE),
  mesurée uniquement sur des annonces que le modèle n'a pas vues ; E = annonces passées.
- **Baselines d'abord :** B0 (prix médian) et B1 (médiane par marque × tranche d'âge). Chaque modèle
  doit les battre.
- **Découpage avant tout apprentissage :** 60 / 20 / 20 avec `random_state = 0`. Le train sert à
  apprendre, la validation à comparer et régler, le test sera utilisé **une seule fois**, à la fin.
- **Aucune fuite de données :** l'imputation, la standardisation et l'encodage sont dans un `Pipeline`
  scikit-learn ajusté sur le train uniquement. L'EDA ne regarde que le train.
- **Cible en log :** le modèle apprend log(prix) et ses prédictions sont reconverties en TND avant de
  calculer les métriques.
- **Prétraitement (`src/features/pipeline.py`) :** 28 colonnes → 184 après encodage. Médiane +
  standardisation pour les nombres, catégorie « inconnu » + one-hot pour les textes, et
  regroupement des catégories rares.

## Choix des méthodes

Une méthode par grande famille, pour qu'aucune ne soit une variante d'une autre :

| Méthode | Famille | Principe | D'où vient le choix |
|---|---|---|---|
| Régression linéaire | linéaire | une somme pondérée des variables | articles [2] et [3] |
| Random Forest | arbres, bagging | la moyenne de 300 arbres indépendants | articles [2] et [3] |
| LightGBM | arbres, boosting | des arbres en série, chacun corrige les erreurs des précédents | meilleur modèle de l'article [2] |
| **SVR (noyau RBF)** | **noyau (SVM)** | le prix d'une voiture vient de sa ressemblance avec les voitures déjà vues | **mon choix personnel** |

**L'ajout du SVR est mon choix.** Aucun des trois articles ne le teste : la revue [1] le cite
seulement parmi les méthodes du domaine. Je l'ai ajouté pour couvrir une quatrième famille, celle des
méthodes à noyau, et parce que nos données lui conviennent : environ 4 600 annonces d'entraînement
(le SVR devient lent sur de très gros jeux) et des variables déjà standardisées par le Pipeline. Ce
choix s'est révélé le meilleur sur la validation. Les raisons complètes sont dans
[`docs/choix-des-methodes.md`](docs/choix-des-methodes.md).

## Articles scientifiques

Le projet s'appuie sur 3 articles lus en entier, choisis sur Google Scholar et ScienceDirect
(détails, critères de fiabilité et articles écartés dans [`docs/bibliographie.md`](docs/bibliographie.md)) :

1. Yapicioglu, F. R., et al. (2026). Residual value prediction in automotive: A review of methods and
   data with research roadmap. *IEEE Access*, 14, 43351–43369.
   https://doi.org/10.1109/ACCESS.2026.3675363
2. Bergmann, S., & Feuerriegel, S. (2025). Machine learning for predicting used car resale prices using
   granular vehicle equipment information. *Expert Systems with Applications*, 263, 125640.
   https://doi.org/10.1016/j.eswa.2024.125640
3. Amik, F. R., Lanard, A., Ismat, A., & Momen, S. (2021). Application of machine learning techniques
   to predict the price of pre-owned cars in Bangladesh. *Information*, 12(12), 514.
   https://doi.org/10.3390/info12120514

## Limites

- **Pas exact :** l'erreur typique est d'environ 11 000 TND sur la validation. Les voitures très
  chères (au-delà de 300 000 TND) pèsent beaucoup dans le RMSE et le R², qui restent modestes (R² ≈ 0,55-0,60).
- **Pas universel :** le modèle ne vaut que pour les voitures particulières sur le marché tunisien, sur
  la période collectée (annonces de 2026). Les utilitaires, taxis et louages sont exclus.
- **Pas causal :** le modèle décrit les prix demandés dans les annonces, pas les prix de vente réels,
  et ne voit pas l'état réel de la voiture.

## Sources et licences

- **Scraping de tayara.tn** (octobre 2026) : uniquement des attributs publics des voitures, collectés
  lentement et dans le respect du `robots.txt`. Aucune donnée personnelle n'est conservée : les numéros
  de téléphone et e-mails sont masqués (`[PHONE]`, `[EMAIL]`).
- **Kaggle « Tunisia Car Prices »** (Jihed Khlifi, licence CC0) :
  https://www.kaggle.com/datasets/jihedkhlifi/tunisia-car-prices. Publié ici avec les téléphones
  masqués.
- **Kaggle « Tunisian Used Cars Data »** (Yosri Zayani, licence MIT) :
  https://www.kaggle.com/datasets/yosrizayani/tunisian-used-cars-data. Données d'environ 2024, gardées
  à part pour un contrôle de dérive, jamais utilisées pour l'apprentissage.
- Les données sont partagées à des fins pédagogiques uniquement.
- Le code est sous [licence MIT](LICENSE).
