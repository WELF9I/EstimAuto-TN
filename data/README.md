# Les données, version par version

Chaque étape de préparation produit une nouvelle version des données, et toutes sont publiées. Lire
les dossiers dans l'ordre 1 → 5 montre ce que chaque étape a changé.

## 1. Données brutes : `raw/`

| Fichier | Source | Annonces | Période |
|---|---|---|---|
| `raw/tayara_ads_20261019.csv` | **notre scraping** de tayara.tn (`src/scraping/tayara_scraper.py`) | 6 364 | octobre 2026 |
| `raw/kaggle/voitures_masked.csv` | Kaggle « Tunisia Car Prices » (Jihed Khlifi, CC0) | 6 914 | février à mai 2026 |
| `raw/kaggle/TN_used_cars_data.csv` | Kaggle « Tunisian Used Cars Data » (Yosri Zayani, MIT) | 5 395 | vers 2024 |

- Les valeurs sont celles des annonces, **sans aucune correction** : prix à 0, années impossibles,
  fautes de frappe… Le nettoyage vient plus tard.
- **Seule modification : les données personnelles sont masquées** par `scripts/masquer_donnees_brutes.py`.
  - Les téléphones et e-mails écrits dans le titre ou la description deviennent `[PHONE]` / `[EMAIL]`
    (3 748 annonces chez Khlifi ; le scraper les masquait déjà au moment de la collecte).
  - Certains vendeurs écrivent leur numéro **dans le champ prix ou kilométrage** (par ex. prix =
    97381891). Une valeur de 8 chiffres qui commence par 2 à 9 et n'est pas un multiple de 1 000 est
    un téléphone, pas un prix en millimes (45 000 000) : elle devient `[PHONE]`. Cela concerne 79
    valeurs du scraping, 181 de Khlifi et 14 de Zayani.
- Le jeu de Zayani (2024) **ne sert pas à l'apprentissage**. Il est gardé à part pour vérifier si les
  prix ont changé entre 2024 et 2026 (contrôle de dérive).

## 2. Colonnes unifiées : `raw/unifie/`

Produit par `src/data/unifier_colonnes.py`. Les trois sources n'ont pas les mêmes noms de colonnes
(`price_tnd`, `prix`, `Price`…). Ce script leur donne **les mêmes noms en français**, sans toucher aux
valeurs. Le dictionnaire des colonnes est dans [`raw/unifie/README.md`](raw/unifie/README.md).

## 3. Nettoyées et fusionnées : `clean/*_nettoye.csv`

Produit par `src/data/nettoyer.py`. Chaque règle est écrite dans **`clean/journal_nettoyage.csv`** avec
le nombre de lignes avant et après.

| Jeu | Avant | Après | Ce qui a été retiré |
|---|---|---|---|
| Scraping | 6 364 | 3 922 | hors périmètre (utilitaires, taxis, épaves…), prix ou année manquants |
| Khlifi | 6 914 | 4 197 | mêmes règles |
| **Fusion scraping + Khlifi** | 8 119 | **7 745** | 219 doublons et 155 quasi-doublons (même voiture republiée) |
| Zayani (contrôle) | 5 395 | 4 126 | mêmes règles, gardé à part |

Ce qui est **corrigé** plutôt que supprimé : prix écrits en milliers (35 → 35 000 TND) ou en millimes
(45 000 000 → 45 000 TND), kilométrages écrits en milliers, années écrites comme une date, marques
mal orthographiées. **Le prix (la cible) n'est jamais inventé :** une annonce sans prix valide est
supprimée.

## 4. Prêtes pour l'apprentissage : `clean/*_final.csv`

Produit par `src/data/variables_derivees.py`. Ajoute :
- `age_annees` (année de l'annonce − année du véhicule) et `km_par_an` ;
- **9 options lues dans le texte de l'annonce** (`opt_toutes_options`, `opt_jantes_alu`, `opt_camera`,
  `opt_gps`, `opt_cuir`, `opt_toit_ouvrant`, `opt_premiere_main`, `opt_importe_fcr`,
  `opt_carnet_entretien`), par simples mots-clés, comme dans l'article de Bergmann & Feuerriegel (2025).

Le titre et la description sont retirés à ce stade : ils ne servent plus.

## 5. Découpage 60 / 20 / 20 : `clean/split/`

Produit par `src/data/decouper.py`, avec le code du cours (`test_size=0.2`, puis `0.25`) et
`random_state = 0`.

| Fichier | Annonces | Rôle |
|---|---|---|
| `train.csv` | 4 647 (60 %) | apprendre les paramètres et ajuster tout le prétraitement |
| `validation.csv` | 1 549 (20 %) | comparer et régler les modèles |
| `test.csv` | 1 549 (20 %) | **évalué une seule fois, à la toute fin (étape 05)**. Aucun script actuel ne le lit. |

`train_prix_implausibles.csv` liste 107 annonces du train dont le prix est plus de 4 fois au-dessus
ou 4 fois en dessous de la médiane de leur groupe marque × tranche d'âge (produit par
`src/features/verifier_pipeline.py`). Elles sont signalées, pas supprimées.

## Note sur la reproduction

Les fichiers de `clean/` sont ceux qui ont **réellement servi** aux résultats publiés. Ils ont été
produits à partir des fichiers bruts originaux, avant le masquage des téléphones dans les colonnes
numériques. Relancer `nettoyer.py` sur les fichiers bruts publiés donne donc **7 693 annonces au lieu
de 7 745** (66 disparaissent, 14 apparaissent), et le découpage change. Une partie des annonces qui
disparaissent avait un numéro de téléphone dans le champ prix, que le nettoyage a lu comme un prix en
millimes et divisé par 1 000 (par ex. une Peugeot 206 de 2001 à 93 653 TND). C'est un défaut connu du
nettoyage actuel.

Les fichiers nettoyés et découpés ne contiennent **aucun numéro de téléphone ni e-mail**.
