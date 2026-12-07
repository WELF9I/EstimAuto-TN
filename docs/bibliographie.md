# Articles scientifiques à la base du projet

**Recherche faite le :** 18 octobre 2026.
**Moteurs (sources primaires uniquement) :** Google Scholar et ScienceDirect.
**Outils de vérification** (pour vérifier une revue, jamais pour trouver un article) : API Crossref,
API DOAJ et la page d'indexation de chaque revue.

Trois articles, tous sur la prédiction du prix des voitures, fiables, et qui couvrent **des aspects
différents**. Les trois ont été **lus en entier**.

## 1. Les 3 articles retenus

| # | Type | Article | Ce qu'il apporte | Lien |
|---|---|---|---|---|
| **[1]** | Revue (survey) | Yapicioglu, F. R., Rigenti, A., Cisci, A., Aksoy, M., Vitali, F., & Longo, L. (2026). Residual value prediction in automotive: A review of methods and data with research roadmap. *IEEE Access*, 14, 43351–43369. | **La carte du domaine :** quelles données, quelles familles de modèles et quelles pratiques d'évaluation sont utilisées (31 études, 2003–2025). Sert à situer notre projet. | https://doi.org/10.1109/ACCESS.2026.3675363 |
| **[2]** | Recherche originale | Bergmann, S., & Feuerriegel, S. (2025). Machine learning for predicting used car resale prices using granular vehicle equipment information. *Expert Systems with Applications*, 263, 125640. | **Algorithmes et variables, avec un protocole rigoureux :** LR, Ridge, Lasso, RF, XGBoost et LightGBM comparés sur 92 239 ventes réelles. Ajouter les équipements baisse la MAE de 3,27 % (test de Wilcoxon, p < 0,001). | https://doi.org/10.1016/j.eswa.2024.125640 |
| **[3]** | Recherche originale | Amik, F. R., Lanard, A., Ismat, A., & Momen, S. (2021). Application of machine learning techniques to predict the price of pre-owned cars in Bangladesh. *Information*, 12(12), 514. | **Le même contexte que nous :** un marché en développement, des annonces **scrapées sur le site national de petites annonces**, des modèles classiques comparés (LR, Lasso, DT, RF, XGBoost) et un modèle **déployé en application web**. | https://doi.org/10.3390/info12120514 |

**Comment ils ont été trouvés :**
- [1] et [3] : Google Scholar, liste « Cité par » de Lessmann & Voß (2017), atteinte par la requête
  `car resale price forecasting regression method comparison`.
- [2] : ScienceDirect, `used car price prediction machine learning` (filtre accès libre, 2019–2026).

## 2. Contrôle de fiabilité

| Critère | [1] Yapicioglu 2026 | [2] Bergmann 2025 | [3] Amik 2021 |
|---|---|---|---|
| Revue avec relecture par les pairs | ✅ *IEEE Access* (DOAJ) | ✅ *Expert Systems with Applications* (Elsevier) | ✅ *Information* (MDPI, DOAJ) |
| Indexée Scopus / WoS | ✅ Scopus et WoS (SCIE) | ✅ Scopus et WoS (SCIE) | ⚠️ Scopus et WoS **ESCI** (pas SCIE) |
| Auteurs et affiliations identifiables | ✅ Univ. de Bologne, University College Cork, TU Dortmund, Lamborghini | ✅ ETH Zurich (conflit d'intérêt déclaré avec le partenaire de données) | ✅ North South University, Dhaka |
| Méthode et données décrites | ✅ moteurs, mots-clés, critères d'inclusion | ✅ données, variables, hyperparamètres, validation croisée à 5 plis | ✅ site source, nettoyage, GridSearchCV, validation croisée à 5 plis |
| Métriques et baselines | ✅ discute MAE, RMSE, R², MAPE | ✅ MAE, RMSE, test de Wilcoxon | ⚠️ pas de baseline naïve |
| Limites discutées | ✅ | ✅ | ⚠️ surtout la petite taille du jeu |

**Pourquoi garder [3] malgré ses réserves :** c'est le seul article fiable trouvé qui suit toute notre
démarche (scraping d'un site national, nettoyage, modèles classiques, application web). Ses faiblesses
(pas de baseline, valeurs aberrantes retirées avec le prix *avant* le découpage, petit jeu de données)
sont justement ce que notre protocole corrige.

**Notre propre vérification :** la revue [1] attribue à [2] un « cadre basé sur CatBoost, MAPE =
5,58 % ». En lisant [2] en entier, on trouve que l'article utilise **LightGBM** et rapporte une
**MAE = 3,40 %** de la valeur relative. D'où l'importance de lire les sources soi-même.

## 3. Ce que les 3 articles nous disent

1. **Les arbres boostés sont les modèles classiques les plus forts** pour le prix des voitures
   (XGBoost, LightGBM) [1][2][3]. Random Forest les suit de près [2][3]. Les modèles linéaires servent
   de référence transparente [1][2][3].
2. **Les variables comptent autant que l'algorithme** [1][2] : âge, kilométrage, marque/modèle,
   carburant, boîte, cylindrée, et les options qu'on peut lire dans le texte des annonces [2].
3. **Le protocole est le point faible de la littérature** [1][3] : pas de baseline, pas de découpage
   standard, pas de contrôle des fuites de données. Un protocole propre fait partie de notre
   contribution.
4. **La même démarche marche dans un marché en développement** [3]. **Aucune étude ne porte sur la
   Tunisie** ni sur un marché d'Afrique du Nord (requête Google Scholar `used car price prediction
   Tunisia`) : c'est le vide que ce projet comble.

## 4. Et le SVR ?

Les articles [2] et [3] ne testent pas le SVR. La revue [1] le cite seulement parmi les méthodes du
domaine (« SVM »). **L'ajout du SVR à la comparaison est donc mon choix personnel**, pas une
recommandation des articles. Il est expliqué dans [`choix-des-methodes.md`](choix-des-methodes.md).

## 5. Articles lus mais écartés

| Article | Pourquoi il est écarté |
|---|---|
| Onay & Kaçmaz (2026), *Erciyes Üniv. Fen Bilimleri Dergisi*. https://doi.org/10.65520/erciyesfen.2001917 | Indexé seulement dans TR Dizin (index national turc), pas Scopus ni WoS |
| Gegic et al. (2019), *TEM Journal*. https://doi.org/10.18421/TEM81-16 | Deux scores finaux différents (87,38 % et 92,38 %), prix transformé en classes, réseau de neurones dans le modèle final |
| Lessmann & Voß (2017), *Int. J. Forecasting*. https://doi.org/10.1016/j.ijforecast.2017.04.003 | Excellent, mais payant et sans version libre légale : on ne cite que ce qu'on a lu en entier |
| Bukvić et al. (2022), *Sustainability*. https://doi.org/10.3390/su142417034 | Seulement 4 variables, une « précision de 95 % » vague, pas de baseline |
| Cui et al. (2022), *Electronics*. https://doi.org/10.3390/electronics11182932 | Méthode principale = réseau de neurones profond (Deep Learning exclu) |
| Arora et al. (2022), *Materials Today: Proceedings*. https://doi.org/10.1016/j.matpr.2022.09.074 | Revue peu adaptée au sujet, « accuracy » pour une tâche de régression |
| Carvalho et al. (2023), *Procedia Computer Science* | Deep Learning |
| Hankar et al. (2022), conférence ISIVC (IEEE), Maroc | Marché voisin, mais article de conférence court (4 pages) |

## 6. Critères de sélection

**Inclusion :** prédit le prix des voitures à partir de caractéristiques tabulaires ; utilise ou
compare du ML classique ; revue relue par les pairs, indexée Scopus ou WoS ; DOI vérifiable ; texte
complet accessible légalement.

**Exclusion :** Deep Learning comme méthode principale ; hors sujet ; revue non indexée ;
incohérences internes ou protocole qui ne soutient pas les conclusions.
