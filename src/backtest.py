"""
backtest.py
===========
Stratégie de pairs trading mean-reversion
sur la paire Danone / Crédit Agricole (CAC 40).

Règles de trading :
    SIGNAL LONG spread  : z_score < -2.0  (spread trop bas)
    SIGNAL SHORT spread : z_score > +2.0  (spread trop haut)
    SORTIE              : |z_score| < 0.5 (retour à la moyenne)
    STOP-LOSS           : |z_score| > 3.5 (protection)
"""

import numpy as np
import pandas as pd
from spread_model import calculer_spread, estimer_ou


def backtest_pairs(prix_x, prix_y, nom_x="X", nom_y="Y",
                   seuil_entree=2.0, seuil_sortie=0.5,
                   seuil_stop=3.5, capital=10_000):
    """
    Simule la stratégie de pairs trading jour par jour.

    Logique :
        - On trade le Z-score du spread
        - Long spread = long Y + short X (spread va monter)
        - Short spread = short Y + long X (spread va baisser)
        - On sort quand le spread revient à 0

    Returns:
        DataFrame avec historique complet du backtest
    """
    res = calculer_spread(prix_x, prix_y, nom_x, nom_y)
    z   = res['z_score'].values
    beta = res['beta']
    dates = prix_x.index

    position  = 0   # 0=flat, 1=long spread, -1=short spread
    pnl_cum   = 0.0
    trades    = []
    historique = []

    prix_x_arr = prix_x.values
    prix_y_arr = prix_y.values

    entry_price_x = 0
    entry_price_y = 0
    entry_z       = 0

    for i in range(1, len(z)):
        z_t   = z[i]
        px    = prix_x_arr[i]
        py    = prix_y_arr[i]
        pnl_trade = 0.0

        # ── Signal d'entrée ──────────────────────────────
        if position == 0:
            if z_t > seuil_entree:
                # Spread trop haut → SHORT spread
                # Short Y (surévalué), Long X
                position = -1
                entry_price_x = px
                entry_price_y = py
                entry_z = z_t
                entry_date = dates[i]

            elif z_t < -seuil_entree:
                # Spread trop bas → LONG spread
                # Long Y (sous-évalué), Short X
                position = 1
                entry_price_x = px
                entry_price_y = py
                entry_z = z_t
                entry_date = dates[i]

        # ── Signal de sortie ─────────────────────────────
        elif position != 0:
            # Sortie normale : retour à la moyenne
            sortie_normale = abs(z_t) < seuil_sortie
            # Stop-loss : spread qui s'écarte encore
            stop_loss = abs(z_t) > seuil_stop

            if sortie_normale or stop_loss:
                # Calcul du P&L
                if position == -1:  # short spread
                    pnl_x = -(px - entry_price_x)  # long X
                    pnl_y = (py - entry_price_y)    # short Y → inversé
                    pnl_trade = -pnl_y + beta * pnl_x
                else:               # long spread
                    pnl_x = -(px - entry_price_x)   # short X → inversé
                    pnl_y = (py - entry_price_y)     # long Y
                    pnl_trade = pnl_y - beta * pnl_x

                pnl_cum += pnl_trade
                trades.append({
                    "date_entree":  entry_date,
                    "date_sortie":  dates[i],
                    "direction":    "SHORT spread" if position == -1 else "LONG spread",
                    "z_entree":     round(entry_z, 3),
                    "z_sortie":     round(z_t, 3),
                    "pnl":          round(pnl_trade, 4),
                    "type_sortie":  "Stop-loss" if stop_loss else "Normal",
                    "duree_jours":  (dates[i] - entry_date).days,
                })
                position = 0

        historique.append({
            "date":      dates[i],
            "z_score":   round(z_t, 4),
            "position":  position,
            "pnl_cum":   round(pnl_cum, 4),
            "prix_x":    round(px, 4),
            "prix_y":    round(py, 4),
        })

    df_hist   = pd.DataFrame(historique).set_index('date')
    df_trades = pd.DataFrame(trades)
    return df_hist, df_trades


def calculer_metriques(df_hist, df_trades, capital=10_000):
    """
    Calcule les métriques de performance de la stratégie.
    """
    if df_trades.empty:
        return {}

    pnl_total    = df_trades['pnl'].sum()
    pnl_moyen    = df_trades['pnl'].mean()
    win_rate     = (df_trades['pnl'] > 0).mean() * 100
    nb_trades    = len(df_trades)
    nb_wins      = (df_trades['pnl'] > 0).sum()
    nb_loss      = (df_trades['pnl'] < 0).sum()
    max_win      = df_trades['pnl'].max()
    max_loss     = df_trades['pnl'].min()

    # Drawdown
    pnl_series   = df_hist['pnl_cum']
    rolling_max  = pnl_series.cummax()
    drawdown     = pnl_series - rolling_max
    max_drawdown = drawdown.min()

    # Rendements journaliers pour Sharpe
    daily_ret    = df_hist['pnl_cum'].diff().fillna(0)
    sharpe       = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)
                    if daily_ret.std() > 0 else 0)

    return {
        "nb_trades":    nb_trades,
        "nb_wins":      nb_wins,
        "nb_loss":      nb_loss,
        "win_rate":     round(win_rate, 1),
        "pnl_total":    round(pnl_total, 4),
        "pnl_moyen":    round(pnl_moyen, 4),
        "max_win":      round(max_win, 4),
        "max_loss":     round(max_loss, 4),
        "max_drawdown": round(max_drawdown, 4),
        "sharpe":       round(sharpe, 3),
        "retour_pct":   round(pnl_total / capital * 100, 2),
    }


# ── Test rapide ──────────────────────────────────────────
if __name__ == "__main__":
    prix = pd.read_csv('../data/cac40_prix.csv',
                       index_col=0, parse_dates=True)

    nom_x, nom_y = "BN.PA", "ACA.PA"

    print("=" * 58)
    print(f"  Backtest Pairs Trading — {nom_x} / {nom_y}")
    print(f"  Seuil entrée : ±2σ  |  Sortie : ±0.5σ  |  Stop : ±3.5σ")
    print("=" * 58)

    df_hist, df_trades = backtest_pairs(
        prix[nom_x], prix[nom_y], nom_x, nom_y
    )

    metriques = calculer_metriques(df_hist, df_trades)

    print(f"\n  Résultats globaux :")
    print(f"    Nb trades total    : {metriques['nb_trades']}")
    print(f"    Wins / Loss        : {metriques['nb_wins']} / {metriques['nb_loss']}")
    print(f"    Win rate           : {metriques['win_rate']}%")
    print(f"    P&L total          : {metriques['pnl_total']:.4f} €")
    print(f"    P&L moyen/trade    : {metriques['pnl_moyen']:.4f} €")
    print(f"    Meilleur trade     : {metriques['max_win']:.4f} €")
    print(f"    Pire trade         : {metriques['max_loss']:.4f} €")
    print(f"    Max drawdown       : {metriques['max_drawdown']:.4f} €")
    print(f"    Sharpe ratio       : {metriques['sharpe']:.3f}")

    print(f"\n  Détail des trades :")
    print(f"  {'Date entrée':<12} {'Direction':<15} "
          f"{'Z entrée':>9} {'Z sortie':>9} "
          f"{'P&L':>8} {'Durée':>7} {'Type'}")
    print("  " + "-" * 75)
    for _, t in df_trades.iterrows():
        print(f"  {str(t['date_entree'])[:10]:<12} "
              f"{t['direction']:<15} "
              f"{t['z_entree']:>9.3f} "
              f"{t['z_sortie']:>9.3f} "
              f"{t['pnl']:>8.4f} "
              f"{t['duree_jours']:>6}j "
              f"{t['type_sortie']}")