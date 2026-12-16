# Détection de fraude dans les transactions mobile money

> ⚠️ **Données simulées.** Ce projet utilise PaySim, un jeu de données **synthétique** calibré sur des journaux réels d'un opérateur de mobile money africain. Aucune transaction n'est réelle et les montants sont en unités PaySim (pas en FCFA).

**▶ [Voir la page du projet et la démonstration animée](https://phareldevx.github.io/mobile-money-fraud/)** : la période de test rejouée transaction par transaction, avec le verdict du modèle et son explication.

## Problème

Dans l'UEMOA, le mobile money est devenu un canal de paiement de masse, souvent le premier accès des ménages aux services financiers. Sa croissance s'accompagne de fraudes (prise de contrôle de comptes, comptes mules, retraits rapides) qui menacent la confiance dans ce système de paiement et justifient la vigilance du superviseur, la BCEAO, qui encadre les émetteurs de monnaie électronique. Ce projet construit et évalue un système d'alerte qui détecte ces fraudes **sur le futur** (découpage temporel), **sans s'appuyer sur des artefacts** du simulateur, avec un **seuil justifié par un coût métier** et des décisions **explicables** transaction par transaction.

## Données

| | |
|---|---|
| Source | [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), E. A. Lopez-Rojas *et al.* (2016) |
| Taille | 6 362 620 transactions, 743 heures (~31 jours) |
| Fraudes | 8 213 (**0,13 %**), uniquement dans les types TRANSFER et CASH_OUT |
| Périmètre modélisé | TRANSFER + CASH_OUT : 2 770 409 transactions |

![Fraude par type](reports/figures/01_fraude_par_type.png)

## Méthode

1. **Découpage temporel.** On entraîne sur le passé et on teste sur le futur : les 80 % premières transactions (steps 1 à 353) servent au train et les 20 % dernières (steps 354 à 743) au test. Le train est lui-même coupé dans le temps en *fit* / *validation* pour régler le seuil. Aucun split aléatoire.
   Le taux de fraude passe de 0,18 % (train) à 0,75 % (test) : le volume légitime chute en fin de simulation alors que la fraude reste stable. Cette **dérive** est conservée, car elle fait partie du problème réel.
2. **Fuite de données.** Les colonnes de soldes trahissent la fraude dans PaySim : 97,6 % des fraudes vident le compte émetteur, et la moitié laisse le solde du bénéficiaire à 0 avant et après la transaction (contre 0,1 % des transactions légitimes). Chaque modèle est donc entraîné **avec** et **sans** ces variables.
3. **Variables sans soldes :** montant, type, heure, et historique du bénéficiaire (nombre et montant des transactions reçues **avant** la transaction courante, donc sans regarder le futur).
4. **Déséquilibre.** Pas d'accuracy : on mesure la PR-AUC, la précision, le rappel, le F1 et la matrice de confusion. Les classes sont pondérées (`class_weight`, `scale_pos_weight`) plutôt que d'utiliser SMOTE.
5. **Modèles.** Isolation Forest (non supervisé), régression logistique (référence) et XGBoost, comparés à la règle existante `isFlaggedFraud`.
6. **Seuil par coût métier.** Une fraude manquée coûte son montant ; une fausse alerte coûte 5 000 unités (contrôle par un analyste et gêne pour le client). Le seuil qui minimise le coût total est choisi sur la validation, puis appliqué tel quel au test.
7. **Interprétabilité.** Valeurs SHAP sur le modèle retenu : importance globale des variables et explication de trois alertes.

![Fuite des soldes](reports/figures/04_fuite_soldes.png)

## Résultats (période de test : 571 456 transactions, 4 270 fraudes)

| Modèle | Variables | PR-AUC | Précision | Rappel | F1 |
|---|---|---:|---:|---:|---:|
| Règle `isFlaggedFraud` | – | 0,010 | 1,000 | 0,003 | 0,006 |
| Isolation Forest | sans soldes | 0,152 | 0,063 | 0,629 | 0,114 |
| Régression logistique | sans soldes | 0,132 | 0,089 | 0,529 | 0,153 |
| **XGBoost** | **sans soldes** | **0,521** | **0,151** | **0,785** | **0,253** |
| Isolation Forest | avec soldes | 0,063 | 0,065 | 0,607 | 0,118 |
| Régression logistique | avec soldes | 0,988 | 0,979 | 0,992 | 0,985 |
| XGBoost | avec soldes | 1,000 | 1,000 | 0,993 | 0,996 |

*Précision, rappel et F1 sont mesurés au seuil optimisé par coût. Pour comparer : un classement aléatoire obtiendrait une PR-AUC de 0,0075.*

**Lecture :**

- **Avec les soldes, les scores sont quasi parfaits.** Sur de la fraude, un tel résultat signale une fuite : le modèle a appris la façon dont le simulateur écrit les soldes, pas le comportement des fraudeurs. Ce résultat n'est pas retenu.
- **Sans les soldes, XGBoost est le modèle retenu.** Sa PR-AUC est 4 fois celle de la régression logistique et 70 fois celle d'un tirage aléatoire. Il détecte **78,5 % des fraudes** et bloque **96,9 % du montant fraudé** du test. La règle `isFlaggedFraud` en bloque 1,1 %.
- **Ce rappel a un prix : environ 1 370 alertes par jour, pour une précision de 15 %.** Un analyste vérifie en moyenne 6 à 7 alertes pour trouver une fraude. Si une fausse alerte coûte plus cher, le seuil monte :

| Coût d'une fausse alerte | Alertes (test) | Précision | Rappel |
|---:|---:|---:|---:|
| 1 000 | 26 585 | 0,130 | 0,810 |
| 5 000 (retenu) | 22 262 | 0,151 | 0,785 |
| 20 000 | 4 289 | 0,491 | 0,493 |
| 100 000 | 1 646 | 0,829 | 0,319 |

C'est un choix de politique, pas seulement de modèle : il dépend des moyens de contrôle disponibles et du niveau de risque toléré.

![Courbes précision-rappel](reports/figures/05_courbes_pr_sans_soldes.png)

![Coût selon le seuil](reports/figures/06_cout_seuil.png)

## Interprétabilité (SHAP)

![Importance SHAP](reports/figures/08_shap_importance.png)

Les variables qui pèsent le plus sont le **montant**, l'**historique du bénéficiaire** (un compte qui a peu reçu dans le passé est plus suspect, ce qui correspond au profil d'un compte mule) et l'**heure** : la nuit, l'activité légitime s'effondre alors que la fraude continue. Chaque alerte peut être expliquée, par exemple :

![Alerte expliquée](reports/figures/10_shap_alerte_1.png)

Ce retrait de 3,5 millions à 6 h du matin est signalé surtout à cause de son montant et de l'heure. Le bénéficiaire avait déjà reçu deux transactions, ce qui atténue un peu le risque. C'est le type d'explication qu'un analyste conformité ou un superviseur peut vérifier et contester. Avec les soldes, les variables de soldes écrasent toutes les autres ([figure](reports/figures/11_shap_avec_soldes.png)), ce qui confirme la fuite.

## Limites et pistes

- **Données simulées.** Les résultats décrivent la fraude telle que PaySim la génère. Sur des données réelles, l'effet de l'heure et des montants serait plus faible et plus bruité.
- **Dérive.** Le taux de fraude du test est 4 fois celui du train. En production, il faudrait surveiller la dérive des données et ré-entraîner le modèle régulièrement.
- **Temps réel.** Les variables d'historique se calculent en continu, mais un déploiement réel demanderait un *feature store* et des décisions en quelques millisecondes.
- **Coût métier.** Le coût d'une fausse alerte est une hypothèse. Il doit être calibré avec l'opérateur, et le seuil réajusté.
- **Pistes :** variables de réseau (graphe émetteur–bénéficiaire pour repérer les comptes mules), calibration des probabilités, validation sur plusieurs fenêtres temporelles successives.

## Reproduire

Python 3.11 ou plus (testé avec 3.13), 16 Go de RAM suffisent. Les deux notebooks s'exécutent en environ 5 minutes sur un processeur portable.

```powershell
git clone <url-du-depot>
cd mobile-money-fraud
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Placer les données dans `data/raw/paysim.csv`, au choix :
- télécharger le fichier depuis [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), le décompresser et le renommer ;
- ou passer par l'API Kaggle (nécessite un compte Kaggle et un jeton d'API) :

```python
# pip install kagglehub
import kagglehub, shutil, glob, os
path = kagglehub.dataset_download("ealaxi/paysim1")
os.makedirs("data/raw", exist_ok=True)
shutil.copy(glob.glob(f"{path}/*.csv")[0], "data/raw/paysim.csv")
```

Puis :

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modelisation.ipynb
python -m src.export_web          # données de la page web (docs/)
python -m http.server --directory docs   # page sur http://localhost:8000
streamlit run app/dashboard.py
```

## Structure

```
├── notebooks/
│   ├── 01_exploration.ipynb    # description, temps, fuite des soldes, règle existante
│   └── 02_modelisation.ipynb   # modèles, seuil par coût, SHAP, export
├── src/
│   ├── data.py                 # chargement (dtypes optimisés, cache Parquet), split temporel
│   ├── features.py             # variables avec / sans soldes
│   ├── models.py               # Isolation Forest, régression logistique, XGBoost
│   ├── evaluate.py             # métriques, coût, seuil, graphiques
│   ├── explain.py              # SHAP
│   └── export_web.py           # échantillon de démonstration pour la page web
├── docs/                       # page web du projet (GitHub Pages) et démonstration animée
├── app/
│   ├── dashboard.py            # tableau de bord Streamlit (seuil interactif)
│   └── data/                   # petit échantillon exporté (< 1 Mo) utilisé par le tableau de bord
└── reports/
    ├── figures/                # graphiques PNG
    └── resultats_test.csv
```

---
*Données : E. A. Lopez-Rojas, A. Elmir, S. Axelsson, « PaySim: A financial mobile money simulator for fraud detection », EMSS 2016.*
