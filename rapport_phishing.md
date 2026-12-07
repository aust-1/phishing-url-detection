# Détection de phishing par URL : rapport de la semaine 3

> **Show me that you understand: Think. Analyze. Surprise me.**

Ce document suit les critères de la diapo « What I Truly Value in Your Reports ». Les chiffres viennent du notebook. Ce qui est déduit sans pouvoir être vérifié est marqué *(hypothèse)*.

**À faire avant de rendre le rapport :** reformuler avec tes propres mots et tester au moins deux ou trois des hypothèses. La diapo demande de montrer ta compréhension, pas de faire du copier-coller.

## 1. Comprendre les concepts

L'idée qui structure le projet est que **la validation doit imiter le déploiement**.

En production, le modèle verra surtout des domaines qu'il n'a jamais vus. Un découpage aléatoire place souvent le même domaine (ex. `google.com`) dans le train et dans l'évaluation : le modèle récite au lieu de généraliser. C'est une **fuite de domaine**, qui viole l'hypothèse d'observations indépendantes.

D'où deux estimations partout :

- **CV aléatoire** : optimiste.
- **CV groupée par domaine** : réaliste.

L'écart entre les deux mesure la fuite : de l'ordre de 0,8 à 1,7 point dans le benchmark de la cellule 3, selon les modèles. De plus, environ 48 % de la validation partage un domaine avec le train.

## 2. Justifier les choix techniques

| Choix                                         | Pourquoi                                                                                                                                                                                   |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Test verrouillé jusqu'à la semaine 4          | Chaque consultation pour décider « consomme » le test. L'estimation finale reste non biaisée.                                                                                              |
| `StratifiedGroupKFold` par domaine            | Reproduit le cas « domaine inconnu » tout en gardant l'équilibre des classes.                                                                                                              |
| Baseline logistique + Dummy                   | Le Dummy (50 %) confirme que le jeu est équilibré, donc que l'accuracy est interprétable. La régression logistique donne une référence simple.                                             |
| LightGBM comme base de travail                | Meilleur en CV par domaine (95,25 %) et environ 3 fois plus rapide que CatBoost (12 s contre 41 s). Le temps d'itération compte quand on enchaîne ablations et CV.                         |
| Log-loss pour le réglage                      | L'objectif est un score de risque calibré, pas seulement une décision. C'est une règle de score propre.                                                                                    |
| `RandomizedSearchCV` (15 essais)              | La grille complète fait 3⁷ = 2 187 combinaisons. La recherche aléatoire est plus efficace quand peu d'hyperparamètres comptent vraiment (Bergstra & Bengio, 2012).                         |
| TF-IDF de caractères, out-of-fold par domaine | Les n-grammes de caractères capturent des motifs lexicaux sans tokenisation par mots. L'OOF empêche le modèle principal de faire confiance à une variable qui a vu ses propres étiquettes. |
| Vote souple                                   | La moyenne des probabilités donne de meilleurs scores qu'un vote majoritaire. Trois algorithmes aux arbres différents ont des erreurs partiellement décorrélées.                           |

## 3. Comparer les alternatives et les compromis

| Alternative                      | Gain                                                                                                                 | Coût                                                                                                               | Décision                                                                  |
| -------------------------------- | -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| Régression logistique → LightGBM | +2,8 pts (94,31 → 97,12 %)                                                                                           | Moins interprétable                                                                                                | Retenu                                                                    |
| CatBoost vs LightGBM             | Équivalent                                                                                                           | 41 s contre 12 s                                                                                                   | LightGBM pour itérer, CatBoost gardé dans le vote                         |
| SVM / MLP                        | 95,5 à 95,8 %                                                                                                        | Plus sensibles à l'échelle, moins bons                                                                             | Écartés                                                                   |
| 81 vs 53 variables               | 95,25 vs 95,14 %                                                                                                     | 28 variables en moins                                                                                              | Équivalent, on garde tout (coût nul pour des arbres)                      |
| LightGBM + TF-IDF seul vs vote   | Accuracy validation 97,96 vs 97,78 % (≈ 3 URL, donc du bruit). Brier 0,0194 → 0,0183. CV par domaine 96,45 → 96,76 % | 3 modèles à maintenir                                                                                              | Vote retenu pour la calibration et la robustesse, **pas pour l'accuracy** |
| Modèle complet vs URL seule      | 97,78 vs 95,51 % en validation, 96,76 vs 92,39 % en CV par domaine                                                   | Le complet exige de visiter la page, WHOIS et trafic (latence, dépendances, risque de visiter un site malveillant) | Dépend du cas d'usage                                                     |

> Pour la dernière ligne, la comparaison n'est pas parfaitement équitable : la version « portable » est un LightGBM seul, pas le vote.

## 4. Esprit critique

- **La validation est réutilisée** pour beaucoup de décisions, donc ses scores sont optimistes. Seul le test verrouillé fait foi.
- **Le bruit statistique est ignoré.** L'écart-type de l'accuracy est d'environ 0,36 pt sur 1 715 URL, et d'environ 0,65 pt sur les ~890 URL de domaines inconnus (√(p(1−p)/n)). Un écart inférieur à 0,5 pt n'est pas concluant. Les folds étant identiques pour tous les modèles (même graine), les comparaisons sont appariées, mais un test de McNemar ou un bootstrap serait plus rigoureux.
- **Une formulation est trop forte.** « Prouve une vraie généralisation » devrait être « suggère », puisque le gain du TF-IDF est plus grand en CV par domaine (+0,84) qu'en CV aléatoire (+0,55).
- **Le notebook n'est pas reproductible de bout en bout.** La recherche aléatoire de la cellule 6 n'est pas utilisée quand `RUN_STACKING=True`. Les paramètres du vote viennent d'Optuna, hors notebook.
- **Les chiffres sont incohérents entre eux :** 97,78 vs 97,73 % pour le vote, Brier 0,0166 vs 0,0170, régression logistique en CV par domaine 93,30 vs 93,54 %. Un rapport rigoureux choisit une source unique.
- **Le seuil de 0,5** n'est jamais justifié.

## 5. Les erreurs comme enseignement

### Ce qui a marché, et pourquoi

- **Les variables externes** : l'URL seule donne 91,36 %, URL + externes 96,94 % (+5,6 pts).
- **Le TF-IDF out-of-fold** : +0,55 pt en CV aléatoire, +0,84 en CV par domaine.
- **Le vote** : amélioration de la calibration.

### Ce qui n'a pas marché, et pourquoi

- **La sélection de variables** n'apporte rien.
- **Le contenu de la page** n'ajoute que +0,18 pt une fois les variables externes présentes.
- **Naive Bayes** plafonne à 64,85 %, probablement parce que l'hypothèse d'indépendance est violée par des variables corrélées *(hypothèse)*.
- **Le réglage intensif** (≈ 260 essais Optuna) plus le vote ne rapporte que +0,02 pt en CV aléatoire et +0,3 en CV par domaine. Les gros gains viennent des **données** (variables, TF-IDF), pas des hyperparamètres.

### Analyse des erreurs

Sur 39 erreurs (23 faux négatifs, 16 faux positifs), voici ce que montrent les 8 pires cas de chaque type :

| Type                                 | Exemple                                                                  | Lecture *(hypothèses)*                                                                   |
| ------------------------------------ | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| FN : phishing sur plateforme réputée | `instagram.com/unicard.us` (page_rank 10, p = 0,003)                     | Les signaux de réputation décrivent l'hôte, pas la page.                                 |
| FN : vieux site probablement piraté  | `cleverhands.com` (≈ 21 ans), `figoodies.com/espace_client` (≈ 16,6 ans) | Un site légitime compromis hérite de sa réputation : limite structurelle de ces signaux. |
| FP : contenu utilisateur             | `plus.google.com/+…`, `blogspot`                                         | Étiquette discutable (bruit d'étiquettes).                                               |
| FP : `domain_age` négatif            | `goldcompass.ru` (−2), `apazdosenhor.org.br` (−1)                        | Valeurs sentinelles d'un échec WHOIS, lues comme un risque.                              |

Pour vérifier la dernière hypothèse, compare le taux d'erreur selon `domain_age < 0`. Ces catégories reposent sur 16 exemples seulement, il faudrait les confirmer sur l'ensemble des erreurs.

## 6. Relier la théorie à l'implémentation

| Concept                                             | Où dans le code                                                                                                                                                                                                          |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Fuite de données, indépendance                      | `StratifiedGroupKFold`, test verrouillé, sélecteur de variables **dans** le pipeline (refit par pli)                                                                                                                     |
| Stacking et prédictions out-of-fold (Wolpert, 1992) | `OutOfFoldProba`                                                                                                                                                                                                         |
| Biais–variance, régularisation                      | `reg_lambda`, `min_child_samples`, `subsample`, `colsample_bytree=0.25` (décorrèle les arbres)                                                                                                                           |
| Diversité d'ensemble                                | LightGBM (feuille par feuille), XGBoost (profondeur 10), CatBoost (arbres symétriques). Le gain d'accuracy est minime, donc les erreurs sont très corrélées *(hypothèse)*, et le vote apporte surtout de la calibration. |
| Discrimination vs calibration                       | L'AUC (0,9978) mesure le classement. Brier et log-loss mesurent les probabilités. La table de risque 1 à 10 en est la traduction pratique.                                                                               |
| Sensibilité à l'échelle                             | `StandardScaler` pour les modèles linéaires, inutile pour les arbres. Les valeurs extrêmes (`web_traffic`) et sentinelles pénalisent probablement la régression logistique *(hypothèse)*.                                |

## 7. Aller au-delà de la consigne

### 7.1 L'effet « domaine inconnu », chiffré

D'après les sorties, environ 4 erreurs sur ~820 URL de domaines vus (≈ 0,5 %) contre environ 35 sur ~890 URL de domaines inconnus (≈ 3,9 %), soit environ 8 fois plus. L'accuracy annoncée dépend donc du mélange vus/inconnus.

### 7.2 Le piège de la fréquence de base

Le jeu est équilibré, mais le trafic réel ne l'est pas. Avec un rappel de 97,3 % et un FPR de 1,86 %, si le phishing représentait 1 % des URL (valeur illustrative), la précision tomberait à environ 35 %. Deux alertes sur trois seraient fausses, malgré 97,7 % d'accuracy.

### 7.3 Une politique à trois zones

Dans la table de risque (`risk = 1 + 9 × P(phishing)`) :

| Niveau | Nb d'URL | Taux réel de phishing | Décision proposée       | Erreurs attendues            |
| ------ | -------- | --------------------- | ----------------------- | ---------------------------- |
| Faible | 853      | 2,0 %                 | Laisser passer          | ≈ 17 phishings manqués       |
| Moyen  | 22       | 54,5 %                | Revue humaine           | —                            |
| Élevé  | 840      | 98,6 %                | Bloquer automatiquement | ≈ 12 sites légitimes bloqués |

Comme les faux négatifs et les faux positifs n'ont pas le même coût, le seuil devrait être choisi par coût, pas fixé à 0,5.

### 7.4 La dérive temporelle

Le jeu est un instantané et le phishing évolue vite. Le benchmark PhishTank prévu en semaine 4 répond à ce point, et un découpage temporel serait l'étape suivante.

---

## 8. Précision et rigueur

Pour que le rapport tienne cette promesse :

- Définir chaque métrique une seule fois.
- Rapporter toujours les deux CV (aléatoire et par domaine).
- Indiquer ce qui est mesuré et ce qui est supposé.
- Garder les limites dans une section à part.

## Annexe : correspondance avec la diapo

| Critère de la diapo                                       | Section |
| --------------------------------------------------------- | ------- |
| Comprendre les concepts, pas juste copier-coller          | 1       |
| Justifier les choix techniques                            | 2       |
| Comparer les alternatives, expliquer les compromis        | 3       |
| Esprit critique, pas d'exécution aveugle                  | 4       |
| Les erreurs sont les meilleurs professeurs                | 5       |
| Relier la théorie à l'implémentation                      | 6       |
| Aller au-delà des consignes, surprendre par la profondeur | 7       |
| Être précis, structuré et rigoureux                       | 8       |
