# Scientific Literature Research Engine

Projet de BE (MOD 7.2, Introduction à la science des données) : un **moteur de recherche** qui, pour un article donné (la *requête*), retrouve parmi ~30 candidats les **5 articles qu'il cite** et écarte les autres.

Tout le travail est dans le notebook [`BE_CS2.ipynb`](BE_CS2.ipynb).

## Les données

Les données ne sont **pas** dans le dépôt (trop volumineuses). Il faut placer ces fichiers dans un dossier `dataset_BE2/` :

| Fichier | Contenu |
|---|---|
| `corpus.jsonl` | 25 657 articles (titre, résumé, auteurs, année, références, citations) |
| `queries.jsonl` | 1 000 requêtes (titre et métadonnées) |
| `valid.tsv` | 700 requêtes avec leurs ~30 candidats, étiquetés 1 (cité) ou 0 (tiré au hasard) |

## Ce qui a été fait

### 1. Exploration des données (EDA)
- 70 375 auteurs distincts dans le corpus, années de 1935 à 2019.
- 20 950 paires requête/candidat dans `valid.tsv`, dont **16,5 % de positifs** : les classes sont déséquilibrées, d'où l'usage de précision, rappel, F1 et AUC plutôt que de l'accuracy.
- Les requêtes ne sont **pas** dans le corpus : on ne dispose que de leur titre.
- 66 % des positifs figurent dans les `references` de la requête (et 0 % des négatifs). Cette liste est presque la réponse, donc on **ne l'utilise pas** comme signal.
- Les positifs d'une même requête sont souvent liés entre eux par des citations, alors que les négatifs ne le sont jamais : un signal possible pour l'approche par graphe.

### 2. Évaluation
Pour chaque requête, on trie ses candidats par cosinus et on compare avec les étiquettes. Métriques : **précision@5, rappel@5, F1@5** (sur les 5 premiers résultats) et **AUC**. Le critère de choix est le F1@5. Les résultats sont des moyennes sur les 700 requêtes.

### 3. Approche creuse (sparse)
On part d'un `CountVectorizer` par défaut sur les titres, puis on améliore **une étape à la fois** : on garde la meilleure option, et la suivante part de là.

| Étape | Option retenue | F1@5 | AUC |
|---|---|---|---|
| 0. Point de départ | CountVectorizer par défaut | 0,462 | 0,717 |
| 1. Mots-outils | supprimés | 0,502 | 0,720 |
| 2. Mots rares (`min_df`) | aucun gain, on garde | 0,502 | 0,720 |
| 3. Mots fréquents (`max_df`) | aucun gain, on garde | 0,502 | 0,720 |
| 4. Taille du vocabulaire | aucun gain, on garde tout | 0,502 | 0,720 |
| 5. Pondération | TF-IDF | 0,506 | 0,723 |
| 6. Racines | stemming de Porter | **0,539** | **0,747** |

Le stemming fait mieux que la lemmatisation WordNet (0,527). Seuls les mots-outils, l'IDF et le stemming ont aidé : réduire le vocabulaire fait perdre les mots rares et précis.

### 4. Approche dense
Embeddings des titres avec `all-MiniLM-L6-v2` (sentence-transformers), calculés **une seule fois** (environ 4 minutes sur CPU) et sauvegardés dans `embeddings/`. Le score est le cosinus entre vecteurs normalisés.

### 5. Comparaison

| Méthode | Précision@5 | Rappel@5 | F1@5 | AUC |
|---|---|---|---|---|
| Creux, par défaut | 0,459 | 0,466 | 0,462 | 0,717 |
| Creux, meilleur (TF-IDF + Porter) | 0,536 | 0,544 | 0,539 | 0,747 |
| **Dense (MiniLM)** | **0,810** | **0,822** | **0,815** | **0,959** |

Le dense gagne environ 0,28 de F1@5 sur le meilleur creux : il rapproche des textes de sens proche même sans mot commun (par exemple une antenne microfluidique et des articles sur l'électro-mouillage).

Précautions : un seul modèle, sur les titres seulement, sans réglage ; et les négatifs sont tirés au hasard, donc plutôt faciles à écarter.

## Ce qui reste à faire
- Section 6 : modèles thématiques (LDA, NMF), exploratoire.
- Sections 7 et 8 : graphe de citations et représentations enrichies par les voisins.
- Tester d'autres encodeurs, et combiner creux et dense.

## Lancer le notebook

```
pip install numpy pandas scikit-learn matplotlib networkx nltk sentence-transformers
```

1. Placer les données dans `dataset_BE2/`.
2. Lancer les cellules **dans l'ordre** : chacune utilise des variables créées plus haut.
3. La cellule des embeddings ne recalcule rien si `embeddings/doc_emb.npy` et `embeddings/query_emb.npy` existent déjà. Pour changer de modèle, supprimer ces fichiers.
4. Le stemming et la lemmatisation utilisent `nltk` ; le dictionnaire WordNet est téléchargé au premier lancement s'il manque.
