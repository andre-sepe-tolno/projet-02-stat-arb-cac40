"""
spread_model.py
===============
Modélisation du spread entre deux actions cointégrées
comme un processus d'Ornstein-Uhlenbeck (OU).

Processus OU :  dZ_t = κ(μ - Z_t)dt + σ dW_t

Paramètres :
    μ : moyenne de long terme (mean-reversion level)
    κ : vitesse de retour à la moyenne (mean-reversion speed)
    σ : volatilité du spread
    t_demi : demi-vie = ln(2)/κ (en jours)
"""

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller


def calculer_spread(prix_x, prix_y, nom_x="X", nom_y="Y"):
    """
    Calcule le spread entre deux actions cointégrées.

    Étape 1 : OLS  Y = α + β*X  → estimer β
    Étape 2 : spread = Y - α - β*X
    Étape 3 : normaliser → z-score = (spread - μ) / σ

    Returns:
        dict avec spread, z-score, beta, alpha
    """
    # Régression OLS
    X = add_constant(prix_x)
    model = OLS(prix_y, X).fit()
    beta  = model.params.iloc[1]
    alpha = model.params.iloc[0]

    # Spread brut
    spread = prix_y - alpha - beta * prix_x

    # Z-score du spread
    mu_spread    = spread.mean()
    sigma_spread = spread.std()
    z_score      = (spread - mu_spread) / sigma_spread

    return {
        "spread":        spread,
        "z_score":       z_score,
        "beta":          beta,
        "alpha":         alpha,
        "mu_spread":     mu_spread,
        "sigma_spread":  sigma_spread,
        "nom_x":         nom_x,
        "nom_y":         nom_y,
    }


def estimer_ou(spread):
    """
    Estime les paramètres du processus Ornstein-Uhlenbeck
    par régression OLS discrète.

    Modèle discret : Z_{t+1} - Z_t = a + b*Z_t + ε_t
    avec :
        κ = -ln(1 + b)   (vitesse mean-reversion)
        μ = -a/b         (moyenne long terme)
        σ = std(ε)       (volatilité)
    """
    Z = spread.values
    dZ = np.diff(Z)           # Z_{t+1} - Z_t
    Z_lag = Z[:-1]            # Z_t

    # OLS : dZ = a + b*Z_lag
    X = add_constant(Z_lag)
    model = OLS(dZ, X).fit()
    a = model.params[0]
    b = model.params[1]

    # Paramètres OU
    kappa = -np.log(1 + b)          # vitesse de retour
    mu    = -a / b                  # moyenne long terme
    sigma = model.resid.std()       # volatilité résiduelle
    t_demi = np.log(2) / kappa      # demi-vie en jours

    return {
        "kappa":   round(kappa, 6),
        "mu":      round(mu, 4),
        "sigma":   round(sigma, 6),
        "t_demi":  round(t_demi, 1),
        "r2":      round(model.rsquared, 4),
    }


def calculer_seuils(z_score, seuil_entree=2.0, seuil_sortie=0.5):
    """
    Calcule les statistiques du z-score et les seuils de trading.

    Logique du signal :
        z > +seuil_entree  → VENDRE le spread (short Y, long X)
        z < -seuil_entree  → ACHETER le spread (long Y, short X)
        |z| < seuil_sortie → FERMER la position
    """
    return {
        "mean":          round(z_score.mean(), 4),
        "std":           round(z_score.std(), 4),
        "min":           round(z_score.min(), 4),
        "max":           round(z_score.max(), 4),
        "seuil_entree":  seuil_entree,
        "seuil_sortie":  seuil_sortie,
        "pct_above":     round((z_score > seuil_entree).mean() * 100, 2),
        "pct_below":     round((z_score < -seuil_entree).mean() * 100, 2),
    }


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":
    prix = pd.read_csv('../data/cac40_prix.csv',
                       index_col=0, parse_dates=True)

    # Meilleure paire : Danone / Crédit Agricole
    nom_x, nom_y = "BN.PA", "ACA.PA"

    print("=" * 55)
    print(f"  Modèle Spread — {nom_x} / {nom_y}")
    print("=" * 55)

    res = calculer_spread(prix[nom_x], prix[nom_y], nom_x, nom_y)

    print(f"\n  Régression OLS :")
    print(f"    {nom_y} = {res['alpha']:.4f} + {res['beta']:.4f} * {nom_x}")
    print(f"    Moyenne du spread  : {res['mu_spread']:.4f}")
    print(f"    Volatilité spread  : {res['sigma_spread']:.4f}")

    print(f"\n  Processus Ornstein-Uhlenbeck :")
    ou = estimer_ou(res['spread'])
    print(f"    κ (vitesse retour) : {ou['kappa']:.6f}")
    print(f"    μ (moyenne LT)     : {ou['mu']:.4f}")
    print(f"    σ (volatilité)     : {ou['sigma']:.6f}")
    print(f"    Demi-vie           : {ou['t_demi']:.1f} jours")
    print(f"    R²                 : {ou['r2']:.4f}")

    print(f"\n  Statistiques du Z-score :")
    seuils = calculer_seuils(res['z_score'])
    print(f"    Min / Max          : {seuils['min']} / {seuils['max']}")
    print(f"    % au-dessus +2σ    : {seuils['pct_above']}%")
    print(f"    % en-dessous -2σ   : {seuils['pct_below']}%")

    print("\n" + "=" * 55)
    print("  Interprétation :")
    print(f"  Demi-vie = {ou['t_demi']:.0f} jours → le spread revient")
    print(f"  à sa moyenne en ~{ou['t_demi']:.0f} jours en moyenne.")
    print("=" * 55)