# Scientific Literature Research Engine

BE de MOD 7.2 (Introduction à la science des données), par Abderrazak Khalil et Salma Ihssan.

Pour un article donné (la requête), il faut retrouver, parmi une trentaine de candidats, ceux qu'il cite. Tout le travail est dans le notebook [`BE_CS2.ipynb`](BE_CS2.ipynb), qu'on a écrit comme un récit : ce qu'on a compris, ce qu'on a essayé, ce qui a marché ou pas.

## Notre démarche

1. **On a commencé par regarder les données.** 25 657 articles, 1 000 requêtes dont 700 étiquetées, et environ 5 candidats pertinents sur 30 par requête. Une requête n'a que son titre, alors qu'un article a aussi un texte.
2. **Un constat nous a fait changer de route.** Une référence de la requête qui est dans le corpus est toujours un candidat pertinent. On a suivi ce fil : les références seules, puis le `cited_by` du candidat, puis un saut par un article intermédiaire (la requête cite A, A cite le candidat). Ces règles font 99,94 % sur Kaggle, mais elles ne lisent pas une seule ligne de texte.
3. **On s'est donc demandé ce que vaut un moteur qui ne lit que le texte.** D'abord une approche creuse (compter les mots en commun), puis un modèle de langue (MiniLM). Entre les deux, une petite démo faite main nous a aidés à comprendre comment un embedding apprend que deux mots sont proches.
4. **On a ajouté la structure, sans toucher à la réponse.** Avec le graphe des citations du corpus, sans les références de la requête, on fait la moyenne entre le vecteur d'un article et ceux des articles qui le citent. C'est notre meilleur moteur.
5. **Pour aller plus loin**, on a regardé de quoi parle le corpus avec un LDA, et essayé un cross-encoder, inspiré de l'attention des Transformers, pour que la requête et le candidat « se regardent ».

## Résultats

Le F1@5 est mesuré sur les 700 requêtes de `valid.tsv`, le score Kaggle sur les 300 requêtes de test :

| Approche | F1@5 | Kaggle |
|---|---|---|
| Règles sur les citations | 0,998 (F1) | **99,94 %** |
| Références de la requête seules | 0,752 (F1) | 82,82 % |
| Creux (TF-IDF + stemming) | 0,539 | 73,60 % |
| Thèmes LDA | 0,499 | 70,80 % |
| Dense (MiniLM) | 0,815 | 89,22 % |
| **Dense + voisins (articles qui citent)** | **0,889** | **94,06 %** |
| Cross-encoder affiné + dense | 0,841 (sur 200 requêtes) | 90,48 % |

## Ce qu'on retient

- **Les citations fournies avec les requêtes contiennent presque la réponse.** C'est pour ça que les règles sont si fortes, et qu'on ne les a jamais utilisées dans nos moteurs.
- **Pour le texte, le sens compte plus que les mots.** Le creux bute sur les synonymes et les homonymes, le dense les gère beaucoup mieux.
- **La structure aide, à condition de bien choisir les voisins** : les articles qui citent apportent beaucoup, les références presque rien.
- **Ce sur quoi un modèle a appris compte plus que sa forme.** MiniLM, qui a vu des paires d'articles qui se citent, bat un cross-encoder qui a appris autre chose.

## Relancer le notebook

Installer les dépendances (Python 3.12) :

```bash
pip install -r requirements.txt
```

Les fichiers de données vont dans `dataset_be2/`, puis on exécute le notebook dans l'ordre. Les embeddings MiniLM sont calculés une seule fois puis gardés dans `embeddings/`. Ce dossier n'est pas sur GitHub, comme les données, parce qu'il est trop gros. Le cross-encoder de la partie 11 a été entraîné à part : le notebook relit ses scores au lieu de le réentraîner. Les soumissions sont écrites dans `submissions/`.
