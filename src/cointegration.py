"""
cointegration.py
================
Test de stationnarité (ADF) et de coïntégration
entre paires d'actions CAC 40.

Théorie :
    Deux séries non-stationnaires X et Y sont cointégrées
    si une combinaison linéaire Z = X - β*Y est stationnaire.
    → le spread Z reviendra toujours vers sa moyenne (mean-reversion).
"""

import numpy as np
import pandas as pd
from itertools import combinations
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


# ── Test ADF (Augmented Dickey-Fuller) ───────────────────

def test_adf(serie, nom=""):
    """
    Teste si une série est stationnaire (ADF test).

    H0 : la série a une racine unitaire (non-stationnaire)
    H1 : la série est stationnaire

    Returns:
        dict avec p-value, statistique, et conclusion
    """
    result = adfuller(serie.dropna(), autolag='AIC')
    p_value = result[1]
    stationnaire = p_value < 0.05

    return {
        "nom":         nom,
        "adf_stat":    round(result[0], 4),
        "p_value":     round(p_value, 4),
        "stationnaire": stationnaire,
        "conclusion":  "✓ Stationnaire" if stationnaire else "✗ Non-stationnaire"
    }


# ── Test de coïntégration Engle-Granger ──────────────────

def test_cointeg(serie_x, serie_y, nom_x="X", nom_y="Y"):
    """
    Teste la coïntégration entre deux séries via
    le test d'Engle-Granger (1987).

    Étape 1 : régression OLS  Y = α + β*X + ε
    Étape 2 : test ADF sur les résidus ε
    Si les résidus sont stationnaires → coïntégration !

    Returns:
        dict avec p-value, beta, et conclusion
    """
    # Régression OLS pour estimer β
    X = add_constant(serie_x)
    model = OLS(serie_y, X).fit()
    beta  = model.params.iloc[1]
    alpha = model.params.iloc[0]

    # Résidus = spread
    residus = serie_y - (alpha + beta * serie_x)

    # Test ADF sur les résidus
    _, p_value, _ = coint(serie_x, serie_y)

    cointeg = p_value < 0.05

    return {
        "paire":       f"{nom_x}/{nom_y}",
        "nom_x":       nom_x,
        "nom_y":       nom_y,
        "beta":        round(beta, 4),
        "alpha":       round(alpha, 4),
        "p_value":     round(p_value, 4),
        "cointeg":     cointeg,
        "conclusion":  "✓ Cointégrée" if cointeg else "✗ Non-cointégrée",
        "residus":     residus,
    }


# ── Recherche des meilleures paires ──────────────────────

def trouver_meilleures_paires(prix, top_n=5):
    """
    Teste toutes les paires possibles et retourne
    les top_n paires les plus cointégrées (p-value la plus basse).

    Pour 12 actions → 66 paires testées.
    """
    tickers = list(prix.columns)
    resultats = []

    print(f"Test de coïntégration sur toutes les paires...")
    print(f"Nombre de paires testées : {len(list(combinations(tickers, 2)))}\n")

    for ticker_x, ticker_y in combinations(tickers, 2):
        res = test_cointeg(
            prix[ticker_x], prix[ticker_y],
            ticker_x, ticker_y
        )
        resultats.append(res)

    # Trier par p-value croissante
    resultats.sort(key=lambda x: x['p_value'])

    print(f"  {'Paire':<20} {'P-value':>8} {'Beta':>8} {'Résultat'}")
    print("  " + "-" * 55)
    for r in resultats[:10]:
        print(f"  {r['paire']:<20} {r['p_value']:>8.4f} "
              f"{r['beta']:>8.4f}  {r['conclusion']}")

    return resultats, resultats[:top_n]


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')

    # Charger les données
    prix = pd.read_csv('../data/cac40_prix.csv',
                       index_col=0, parse_dates=True)

    print("=" * 60)
    print("  Test ADF — Stationnarité des prix (niveau)")
    print("=" * 60)
    for col in prix.columns:
        r = test_adf(prix[col], col)
        print(f"  {r['nom']:<10} p={r['p_value']:.4f}  {r['conclusion']}")

    print("\n" + "=" * 60)
    print("  Test ADF — Stationnarité des rendements")
    print("=" * 60)
    rendements = np.log(prix / prix.shift(1)).dropna()
    for col in rendements.columns:
        r = test_adf(rendements[col], col)
        print(f"  {r['nom']:<10} p={r['p_value']:.4f}  {r['conclusion']}")

    print("\n" + "=" * 60)
    print("  Recherche des meilleures paires cointégrées")
    print("=" * 60)
    tous, top5 = trouver_meilleures_paires(prix, top_n=5)

    print(f"\n  Top 5 paires cointégrées :")
    print("  " + "=" * 55)
    for i, r in enumerate(top5):
        print(f"  {i+1}. {r['paire']:<20} p={r['p_value']:.4f}  β={r['beta']:.4f}")