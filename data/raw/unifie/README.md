# Datasets bruts avec des noms de colonnes unifiés

Générés par `python src/data/unifier_colonnes.py` (étape 03.2, avant le nettoyage).

- **Ce qui change :** uniquement le nom et l'ordre des colonnes.
- **Ce qui ne change pas :** les lignes et les valeurs, qui restent brutes (prix à 0, années invalides, etc. sont encore là).
- **Seule exception :** les téléphones et e-mails sont masqués (`[PHONE]`, `[EMAIL]`), dans le texte comme dans les colonnes numériques (voir `scripts/masquer_donnees_brutes.py`).
- **Format :** CSV en UTF-8 avec BOM, pour que Excel et LibreOffice affichent bien les accents.

| Fichier | Source | Lignes | Colonnes |
|---|---|---|---|
| `scraping_tayara_2026.csv` | Notre scraping de tayara.tn (`tayara_ads_20261019.csv`) | 6 364 | 20 |
| `kaggle_khlifi_2026.csv` | Kaggle « Tunisia Car Prices » (`voitures_masked.csv`) | 6 914 | 18 |
| `kaggle_zayani_2024.csv` | Kaggle « Tunisian Used Cars Data » (`TN_used_cars_data.csv`) | 5 395 | 14 |

## Dictionnaire des colonnes

| Nom unifié | Signification | Scraping (original) | Khlifi (original) | Zayani (original) |
|---|---|---|---|---|
| `id` | Numéro de ligne (pas une variable) | `id` | — | — |
| `marque` | Marque du véhicule | `brand` | `marque` | `brand` |
| `modele` | Modèle | `model` | `modele` | `model` |
| `annee` | Année de mise en circulation | `year` | `annee` | `year` |
| `kilometrage_km` | Kilométrage, en km | `mileage_km` | `kilometrage` | `Mileage` |
| `carburant` | Essence, Diesel, Hybride… | `fuel` | `carburant` | `fuel` |
| `boite_vitesses` | Manuelle / Automatique | `gearbox` | `boite` | `gearbox` |
| `cylindree` | Cylindrée en texte (« 1.2L ») | `engine_size` | `cylindree` | `engine_size` |
| `puissance_fiscale_cv` | Puissance fiscale, en CV | `fiscal_power_cv` | `puissance_fiscale` | `horsepower` ⚠️ |
| `carrosserie` | Berline, Compacte, 4 x 4… | `body_type` | `carrosserie` | `car_body` |
| `couleur` | Couleur | `color` | `couleur` | `Vehicle_color` |
| `etat` | Avec kilométrage, Nouveau, RS… | `condition` | `etat` | `Vehicle_condition` |
| `prix_tnd` | Prix demandé, en dinars (**cible**) | `price_tnd` | `prix` | `Price` |
| `gouvernorat` | Gouvernorat de l'annonce | `governorate` | `gouvernorat` | `location` |
| `delegation` | Délégation | `delegation` | `delegation` | — |
| `date_publication` | Date et heure exactes de publication | `published_on` | `date_publication` | — |
| `anciennete_annonce` | Âge relatif de l'annonce (« 3 months ago ») ⚠️ | — | — | `time_posted` |
| `titre` | Titre de l'annonce | `title` | `titre` | — |
| `description` | Texte de l'annonce | `description` | `description` | — |
| `categorie` | Catégorie Tayara (toujours « véhicules ») | — | `categorie` | — |
| `nb_images` | Nombre de photos | `n_images` | — | — |
| `urls_images` | Liens des photos (jamais utilisés) | `image_urls` | — | — |

⚠️ **Deux pièges levés par le renommage :**
- **`horsepower` de Zayani n'est pas la puissance réelle.** Ses valeurs vont de 3 à 15 : c'est la puissance fiscale. Elle est donc renommée `puissance_fiscale_cv`.
- **`time_posted` de Zayani n'est pas une date.** C'est un texte relatif (« 3 months ago »). Il garde son propre nom, `anciennete_annonce`, pour ne pas être confondu avec `date_publication`.
