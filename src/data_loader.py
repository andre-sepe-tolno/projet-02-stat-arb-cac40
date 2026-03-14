"""
data_loader.py
==============
Téléchargement et préparation des données CAC 40
via yfinance sur 5 ans.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os

# ── Actions CAC 40 sélectionnées ─────────────────────────
CAC40_TICKERS = {
    "AI.PA":  "Air Liquide",
    "BNP.PA": "BNP Paribas",
    "SAN.PA": "Sanofi",
    "TTE.PA": "TotalEnergies",
    "MC.PA":  "LVMH",
    "OR.PA":  "L'Oréal",
    "SU.PA":  "Schneider Electric",
    "BN.PA":  "Danone",
    "DG.PA":  "Vinci",
    "RMS.PA": "Hermès",
    "CAP.PA": "Capgemini",
    "ACA.PA": "Crédit Agricole",
}

def telecharger_donnees(tickers=None, periode="5y", save=True):
    """
    Télécharge les prix de clôture ajustés sur 5 ans
    pour les actions CAC 40 sélectionnées.

    Returns:
        DataFrame : prix de clôture (colonnes = tickers)
    """
    if tickers is None:
        tickers = list(CAC40_TICKERS.keys())

    print(f"Téléchargement de {len(tickers)} actions sur {periode}...")

    prix = {}
    for ticker in tickers:
        try:
            data = yf.download(ticker, period=periode,
                               auto_adjust=True, progress=False)
            if len(data) > 100:
                prix[ticker] = data['Close'].squeeze()
                print(f"  ✓ {ticker:10s} — {CAC40_TICKERS.get(ticker, ticker)}")
            else:
                print(f"  ✗ {ticker:10s} — données insuffisantes")
        except Exception as e:
            print(f"  ✗ {ticker:10s} — erreur : {e}")

    df = pd.DataFrame(prix).dropna()
    print(f"\n  Période   : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"  Nb jours  : {len(df)}")
    print(f"  Nb titres : {len(df.columns)}")

    if save:
        os.makedirs('../data', exist_ok=True)
        df.to_csv('../data/cac40_prix.csv')
        print(f"  Sauvegardé : data/cac40_prix.csv")

    return df


def calculer_rendements(prix):
    """
    Calcule les rendements logarithmiques journaliers.
    log(P_t / P_{t-1})
    """
    return np.log(prix / prix.shift(1)).dropna()


def normaliser_prix(prix):
    """
    Normalise les prix à 100 à la date initiale.
    Permet de comparer visuellement les trajectoires.
    """
    return prix / prix.iloc[0] * 100


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":
    df = telecharger_donnees()
    rendements = calculer_rendements(df)

    print("\n  Statistiques des rendements journaliers :")
    print(f"  {'Ticker':<10} {'Moy (%)':>8} {'Vol (%)':>8} {'Sharpe':>8}")
    print("  " + "-" * 38)
    for col in rendements.columns:
        moy = rendements[col].mean() * 100
        vol = rendements[col].std() * 100
        sharpe = moy / vol * np.sqrt(252)
        nom = CAC40_TICKERS.get(col, col)
        print(f"  {col:<10} {moy:>8.3f} {vol:>8.3f} {sharpe:>8.2f}  {nom}")