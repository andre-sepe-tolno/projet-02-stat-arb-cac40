"""
app.py — Dashboard Streamlit Projet 02
=======================================
Stat Arb & Pairs Trading — CAC 40
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data_loader import CAC40_TICKERS, calculer_rendements, normaliser_prix
from cointegration import test_cointeg
from spread_model import calculer_spread, estimer_ou
from backtest import backtest_pairs, calculer_metriques

# ── Configuration ─────────────────────────────────────────
st.set_page_config(
    page_title="Stat Arb — CAC 40",
    page_icon="📊",
    layout="wide"
)

NAVY = '#1e3c72'
BLUE = '#2a5298'

st.title("📊 Stat Arb — Pairs Trading CAC 40")
st.markdown("**Coïntégration · Spread OU · Backtest Mean-Reversion**")
st.markdown("---")

# ── Chargement données ────────────────────────────────────
@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'cac40_prix.csv')
    return pd.read_csv(path, index_col=0, parse_dates=True)

prix = load_data()
tickers = list(prix.columns)
noms = [CAC40_TICKERS.get(t, t) for t in tickers]

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.header("⚙️ Paramètres")

ticker_x = st.sidebar.selectbox(
    "Action 1 (X)", tickers,
    index=tickers.index("BN.PA"),
    format_func=lambda t: f"{t} — {CAC40_TICKERS.get(t, t)}"
)
ticker_y = st.sidebar.selectbox(
    "Action 2 (Y)", tickers,
    index=tickers.index("ACA.PA"),
    format_func=lambda t: f"{t} — {CAC40_TICKERS.get(t, t)}"
)

st.sidebar.markdown("---")
st.sidebar.header("📈 Stratégie")
seuil_entree = st.sidebar.slider("Seuil d'entrée (σ)", 1.0, 3.0, 2.0, step=0.1)
seuil_sortie = st.sidebar.slider("Seuil de sortie (σ)", 0.1, 1.0, 0.5, step=0.1)
seuil_stop   = st.sidebar.slider("Stop-loss (σ)", 2.5, 5.0, 3.5, step=0.1)

# ── Calculs ───────────────────────────────────────────────
nom_x = CAC40_TICKERS.get(ticker_x, ticker_x)
nom_y = CAC40_TICKERS.get(ticker_y, ticker_y)

res_coint = test_cointeg(prix[ticker_x], prix[ticker_y], ticker_x, ticker_y)
res_spread = calculer_spread(prix[ticker_x], prix[ticker_y], ticker_x, ticker_y)
ou = estimer_ou(res_spread['spread'])
df_hist, df_trades = backtest_pairs(
    prix[ticker_x], prix[ticker_y], ticker_x, ticker_y,
    seuil_entree=seuil_entree,
    seuil_sortie=seuil_sortie,
    seuil_stop=seuil_stop
)
metriques = calculer_metriques(df_hist, df_trades)

# ════ SECTION 1 — Coïntégration ══════════════════════════
st.header("1. Test de Coïntégration")

cointeg_status = "✅ Cointégrée" if res_coint['cointeg'] else "❌ Non-cointégrée"
col1, col2, col3, col4 = st.columns(4)
col1.metric("Paire", f"{ticker_x} / {ticker_y}")
col2.metric("P-value", f"{res_coint['p_value']:.4f}")
col3.metric("Beta (β)", f"{res_coint['beta']:.4f}")
col4.metric("Coïntégration", cointeg_status)

# Prix normalisés
prix_norm = normaliser_prix(prix[[ticker_x, ticker_y]])
fig1, ax1 = plt.subplots(figsize=(14, 4))
fig1.patch.set_facecolor('white')
ax1.plot(prix_norm.index, prix_norm[ticker_x],
         color='steelblue', lw=2, label=f'{ticker_x} — {nom_x}')
ax1.plot(prix_norm.index, prix_norm[ticker_y],
         color='tomato', lw=2, label=f'{ticker_y} — {nom_y}')
ax1.axhline(100, color='gray', ls='--', alpha=0.5)
ax1.set_title(f'Prix normalisés — {nom_x} vs {nom_y}', fontweight='bold')
ax1.set_ylabel('Prix normalisé (base 100)')
ax1.legend(); ax1.grid(alpha=0.3)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
plt.tight_layout()
st.pyplot(fig1)
plt.close()

# ════ SECTION 2 — Spread & OU ════════════════════════════
st.markdown("---")
st.header("2. Modèle de Spread — Ornstein-Uhlenbeck")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Demi-vie", f"{ou['t_demi']} jours")
col2.metric("κ (vitesse)", f"{ou['kappa']:.5f}")
col3.metric("μ (moyenne LT)", f"{ou['mu']:.4f}")
col4.metric("σ (volatilité)", f"{ou['sigma']:.5f}")

fig2, axes2 = plt.subplots(2, 1, figsize=(14, 8))
fig2.patch.set_facecolor('white')

# Spread brut
axes2[0].plot(prix.index, res_spread['spread'],
              color='steelblue', lw=1.5, label='Spread')
axes2[0].axhline(res_spread['mu_spread'], color='red',
                 ls='--', alpha=0.7, label='Moyenne')
axes2[0].fill_between(
    prix.index,
    res_spread['mu_spread'] - res_spread['sigma_spread'],
    res_spread['mu_spread'] + res_spread['sigma_spread'],
    alpha=0.1, color='steelblue', label='±1σ'
)
axes2[0].set_title(f'Spread brut — {nom_x} / {nom_y}', fontweight='bold')
axes2[0].set_ylabel('Spread (€)')
axes2[0].legend(); axes2[0].grid(alpha=0.3)

# Z-score
axes2[1].plot(prix.index, res_spread['z_score'],
              color='purple', lw=1.5, label='Z-score')
axes2[1].axhline(0,              color='black', ls='-',  lw=0.8, alpha=0.4)
axes2[1].axhline(seuil_entree,   color='red',   ls='--', lw=1.5, alpha=0.8,
                 label=f'+{seuil_entree}σ SHORT')
axes2[1].axhline(-seuil_entree,  color='green', ls='--', lw=1.5, alpha=0.8,
                 label=f'-{seuil_entree}σ LONG')
axes2[1].axhline(seuil_sortie,   color='gray',  ls=':',  lw=1,   alpha=0.6)
axes2[1].axhline(-seuil_sortie,  color='gray',  ls=':',  lw=1,   alpha=0.6,
                 label=f'±{seuil_sortie}σ sortie')
axes2[1].fill_between(
    prix.index, seuil_entree, res_spread['z_score'],
    where=res_spread['z_score'] > seuil_entree,
    alpha=0.2, color='red'
)
axes2[1].fill_between(
    prix.index, -seuil_entree, res_spread['z_score'],
    where=res_spread['z_score'] < -seuil_entree,
    alpha=0.2, color='green'
)
axes2[1].set_title(
    f'Z-score du spread — Demi-vie = {ou["t_demi"]:.0f} jours',
    fontweight='bold'
)
axes2[1].set_ylabel('Z-score (σ)')
axes2[1].legend(); axes2[1].grid(alpha=0.3)

for ax in axes2:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
st.pyplot(fig2)
plt.close()

# ════ SECTION 3 — Backtest ═══════════════════════════════
st.markdown("---")
st.header("3. Backtest de la Stratégie")

if metriques:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nb trades",   metriques['nb_trades'])
    col2.metric("Win rate",    f"{metriques['win_rate']}%")
    col3.metric("Sharpe ratio", metriques['sharpe'])
    col4.metric("P&L total",   f"{metriques['pnl_total']:.4f} €")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Meilleur trade", f"{metriques['max_win']:.4f} €")
    col2.metric("Pire trade",     f"{metriques['max_loss']:.4f} €")
    col3.metric("Max drawdown",   f"{metriques['max_drawdown']:.4f} €")
    col4.metric("Nb wins / loss", f"{metriques['nb_wins']} / {metriques['nb_loss']}")
else:
    st.warning("Aucun trade généré avec ces paramètres. Essaie de baisser le seuil d'entrée.")

# Graphique backtest
fig3, axes3 = plt.subplots(3, 1, figsize=(14, 11))
fig3.patch.set_facecolor('white')

axes3[0].plot(df_hist.index, df_hist['z_score'],
              color='purple', lw=1.5, label='Z-score')
axes3[0].axhline(seuil_entree,  color='red',   ls='--', lw=1.5, alpha=0.7,
                 label=f'+{seuil_entree}σ')
axes3[0].axhline(-seuil_entree, color='green', ls='--', lw=1.5, alpha=0.7,
                 label=f'-{seuil_entree}σ')
axes3[0].axhline(0, color='black', ls='-', lw=0.8, alpha=0.4)
if not df_trades.empty:
    for _, t in df_trades.iterrows():
        c = 'red' if t['direction'] == 'SHORT spread' else 'green'
        axes3[0].axvline(t['date_entree'], color=c, alpha=0.4, lw=1.5)
axes3[0].set_title('Z-score avec signaux de trading', fontweight='bold')
axes3[0].set_ylabel('Z-score')
axes3[0].legend(); axes3[0].grid(alpha=0.3)

axes3[1].fill_between(df_hist.index, 0, df_hist['position'],
    where=df_hist['position'] > 0, alpha=0.4, color='green', label='Long spread')
axes3[1].fill_between(df_hist.index, 0, df_hist['position'],
    where=df_hist['position'] < 0, alpha=0.4, color='red', label='Short spread')
axes3[1].set_title('Position en cours', fontweight='bold')
axes3[1].set_ylabel('Position')
axes3[1].set_yticks([-1, 0, 1])
axes3[1].legend(); axes3[1].grid(alpha=0.3)

axes3[2].plot(df_hist.index, df_hist['pnl_cum'],
              color='steelblue', lw=2, label='P&L cumulé')
axes3[2].axhline(0, color='red', ls='--', alpha=0.6)
axes3[2].fill_between(df_hist.index, 0, df_hist['pnl_cum'],
    where=df_hist['pnl_cum'] >= 0, alpha=0.2, color='green')
axes3[2].fill_between(df_hist.index, 0, df_hist['pnl_cum'],
    where=df_hist['pnl_cum'] < 0, alpha=0.2, color='red')
axes3[2].set_title('P&L cumulé', fontweight='bold')
axes3[2].set_ylabel('P&L (€)')
axes3[2].set_xlabel('Date')
axes3[2].legend(); axes3[2].grid(alpha=0.3)

for ax in axes3:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle(
    f'Backtest Pairs Trading — {ticker_x}/{ticker_y} (2021–2026)',
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
st.pyplot(fig3)
plt.close()

# Tableau des trades
if not df_trades.empty:
    st.markdown("#### Détail des trades")
    df_display = df_trades.copy()
    df_display['date_entree'] = df_display['date_entree'].astype(str).str[:10]
    df_display['date_sortie'] = df_display['date_sortie'].astype(str).str[:10]
    st.dataframe(df_display, use_container_width=True)

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:gray; font-size:0.85em'>
    Projet 02 — Stat Arb & Pairs Trading · CAC 40 · 2021–2026<br>
    Tolno Andre Sepe · Candidature M1 Maths & Applications — Sorbonne Université
</div>
""", unsafe_allow_html=True)