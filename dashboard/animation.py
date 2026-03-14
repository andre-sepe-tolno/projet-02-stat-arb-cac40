"""
animation.py — Version 2
========================
Animation complète : toutes les actions CAC 40 + pairs trading
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from data_loader import CAC40_TICKERS
from spread_model import calculer_spread, estimer_ou
from backtest import backtest_pairs, calculer_metriques

st.set_page_config(
    page_title="Animation CAC 40 + Pairs Trading",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Animation — CAC 40 en Mouvement")
st.markdown("Toutes les actions + ta paire en surbrillance · Jour par jour")
st.markdown("---")


@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'cac40_prix.csv')
    return pd.read_csv(path, index_col=0, parse_dates=True)


prix = load_data()
tickers = list(prix.columns)
dates = prix.index

# ── Sidebar ───────────────────────────────────────────────
st.sidebar.header("🎮 Contrôles")

ticker_x = st.sidebar.selectbox(
    "⭐ Action 1 (X)", tickers,
    index=tickers.index("BN.PA"),
    format_func=lambda t: f"{t} — {CAC40_TICKERS.get(t, t)}"
)
ticker_y = st.sidebar.selectbox(
    "⭐ Action 2 (Y)", tickers,
    index=tickers.index("ACA.PA"),
    format_func=lambda t: f"{t} — {CAC40_TICKERS.get(t, t)}"
)

st.sidebar.markdown("---")
vitesse = st.sidebar.select_slider(
    "⏩ Vitesse",
    options=["Très lente", "Lente", "Normale", "Rapide", "Très rapide"],
    value="Rapide"
)
delay_map = {
    "Très lente": 0.15, "Lente": 0.07,
    "Normale": 0.03, "Rapide": 0.008, "Très rapide": 0.001
}
delay = delay_map[vitesse]
pas = st.sidebar.slider("📊 Pas (jours)", 1, 10, 3)
seuil = st.sidebar.slider("📏 Seuil Z-score (σ)", 1.0, 3.0, 2.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.markdown("**Légende :**")
st.sidebar.markdown("🔵 Action X sélectionnée")
st.sidebar.markdown("🔴 Action Y sélectionnée")
st.sidebar.markdown("⚫ Autres actions CAC 40")
st.sidebar.markdown("🟠 Curseur de progression")

# ── Calculs ───────────────────────────────────────────────
nom_x = CAC40_TICKERS.get(ticker_x, ticker_x)
nom_y = CAC40_TICKERS.get(ticker_y, ticker_y)

res = calculer_spread(prix[ticker_x], prix[ticker_y], ticker_x, ticker_y)
ou = estimer_ou(res['spread'])
df_hist, df_trades = backtest_pairs(
    prix[ticker_x], prix[ticker_y], ticker_x, ticker_y,
    seuil_entree=seuil
)
metriques = calculer_metriques(df_hist, df_trades)

prix_norm = prix / prix.iloc[0] * 100
z_full = res['z_score'].values
pnl_full = df_hist['pnl_cum']

# ── Métriques live ────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
m_date = col1.empty()
m_px = col2.empty()
m_py = col3.empty()
m_z = col4.empty()
m_pnl = col5.empty()

# ── Bouton ────────────────────────────────────────────────
col_btn, col_info = st.columns([1, 4])
start = col_btn.button("▶️ Lancer", type="primary", use_container_width=True)
col_info.markdown(
    f"*{nom_x} vs {nom_y} · Demi-vie : **{ou['t_demi']:.0f} jours** · "
    f"{len(df_trades)} trades · Sharpe : **{metriques.get('sharpe', '—')}***"
)

chart = st.empty()
MIN_W = 60


def draw_frame(i):
    dates_i = dates[:i]
    z_i = z_full[:i]
    pnl_i = pnl_full.iloc[:i]
    z_now = z_full[i - 1]
    pnl_now = pnl_full.iloc[i - 1]
    pos = df_hist['position'].iloc[i - 1] if i <= len(df_hist) else 0

    if pos == 1:
        pos_color, pos_label = 'green', '🟢 LONG'
    elif pos == -1:
        pos_color, pos_label = 'red', '🔴 SHORT'
    else:
        pos_color, pos_label = 'gray', '⚪ Flat'

    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor('white')
    gs = fig.add_gridspec(3, 2, height_ratios=[2, 1.2, 1], hspace=0.45, wspace=0.3)

    ax_all = fig.add_subplot(gs[0, :])
    ax_z = fig.add_subplot(gs[1, 0])
    ax_pnl = fig.add_subplot(gs[1, 1])
    ax_rank = fig.add_subplot(gs[2, :])

    # ── PLOT 1 : Toutes les actions ───────────────────────
    autres = [t for t in tickers if t not in [ticker_x, ticker_y]]
    for t in autres:
        ax_all.plot(dates_i, prix_norm[t].iloc[:i],
                    color='#aaaaaa', lw=0.8, alpha=0.5)

    ax_all.axhline(100, color='black', ls='--', alpha=0.3, lw=1)
    ax_all.plot(dates_i, prix_norm[ticker_x].iloc[:i],
                color='steelblue', lw=2.5,
                label=f'⭐ {ticker_x} — {nom_x}', zorder=5)
    ax_all.plot(dates_i, prix_norm[ticker_y].iloc[:i],
                color='tomato', lw=2.5,
                label=f'⭐ {ticker_y} — {nom_y}', zorder=5)

    v_x = prix_norm[ticker_x].iloc[i - 1]
    v_y = prix_norm[ticker_y].iloc[i - 1]

    ax_all.scatter([dates_i[-1]], [v_x],
                   color='steelblue', s=80, zorder=10, edgecolors='white', lw=1.5)
    ax_all.scatter([dates_i[-1]], [v_y],
                   color='tomato', s=80, zorder=10, edgecolors='white', lw=1.5)
    ax_all.annotate(f' {v_x:.0f}', xy=(dates_i[-1], v_x),
                    fontsize=8, color='steelblue', fontweight='bold', va='center')
    ax_all.annotate(f' {v_y:.0f}', xy=(dates_i[-1], v_y),
                    fontsize=8, color='tomato', fontweight='bold', va='center')
    ax_all.axvline(dates_i[-1], color='orange', lw=1.5, alpha=0.7)
    ax_all.set_title(
        f'CAC 40 — Toutes les actions (base 100) · Jour {i}/{len(dates)} ({int(i / len(dates) * 100)}%)',
        fontweight='bold', fontsize=12
    )
    ax_all.set_ylabel('Prix normalisé (base 100)')
    ax_all.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax_all.grid(alpha=0.25)
    ax_all.set_xlim(dates[MIN_W], dates[-1])
    ax_all.spines['top'].set_visible(False)
    ax_all.spines['right'].set_visible(False)

    # ── PLOT 2 : Z-score ──────────────────────────────────
    ax_z.plot(dates_i, z_i, color='purple', lw=1.5)
    ax_z.axhline(0, color='black', ls='-', lw=0.7, alpha=0.4)
    ax_z.axhline(seuil, color='red', ls='--', lw=1.2, alpha=0.8)
    ax_z.axhline(-seuil, color='green', ls='--', lw=1.2, alpha=0.8)
    ax_z.fill_between(dates_i, seuil, z_i,
                      where=np.array(z_i) > seuil, alpha=0.25, color='red')
    ax_z.fill_between(dates_i, -seuil, z_i,
                      where=np.array(z_i) < -seuil, alpha=0.25, color='green')
    ax_z.scatter([dates_i[-1]], [z_now],
                 color=pos_color, s=100, zorder=5, edgecolors='black', lw=1)
    ax_z.axvline(dates_i[-1], color='orange', lw=1.2, alpha=0.7)
    ax_z.set_title(f'Z-score · {pos_label} · {z_now:+.2f}σ', fontweight='bold', fontsize=10)
    ax_z.set_ylabel('Z-score (σ)')
    ax_z.grid(alpha=0.25)
    ax_z.set_xlim(dates[MIN_W], dates[-1])
    ax_z.spines['top'].set_visible(False)
    ax_z.spines['right'].set_visible(False)

    # ── PLOT 3 : P&L ──────────────────────────────────────
    ax_pnl.plot(pnl_i.index, pnl_i.values, color='steelblue', lw=2)
    ax_pnl.axhline(0, color='red', ls='--', alpha=0.6)
    ax_pnl.fill_between(pnl_i.index, 0, pnl_i.values,
                        where=pnl_i.values >= 0, alpha=0.2, color='green')
    ax_pnl.fill_between(pnl_i.index, 0, pnl_i.values,
                        where=pnl_i.values < 0, alpha=0.2, color='red')
    if len(pnl_i) > 0:
        ax_pnl.scatter([pnl_i.index[-1]], [pnl_now],
                       color='steelblue', s=80, zorder=5)
        ax_pnl.axvline(pnl_i.index[-1], color='orange', lw=1.2, alpha=0.7)
    ax_pnl.set_title(f'P&L cumulé · {pnl_now:+.3f} €', fontweight='bold', fontsize=10)
    ax_pnl.set_ylabel('P&L (€)')
    ax_pnl.grid(alpha=0.25)
    ax_pnl.set_xlim(dates[MIN_W], dates[-1])
    ax_pnl.spines['top'].set_visible(False)
    ax_pnl.spines['right'].set_visible(False)

    # ── PLOT 4 : Ranking bar chart ────────────────────────
    perf_now = {t: prix_norm[t].iloc[i - 1] - 100 for t in tickers}
    perf_sorted = dict(sorted(perf_now.items(), key=lambda x: x[1]))
    labels = [CAC40_TICKERS.get(t, t).split()[0] for t in perf_sorted]
    values = list(perf_sorted.values())

    bar_colors = []
    for t, v in perf_sorted.items():
        if t == ticker_x:
            bar_colors.append('steelblue')
        elif t == ticker_y:
            bar_colors.append('tomato')
        elif v >= 0:
            bar_colors.append('#4CAF50')
        else:
            bar_colors.append('#f44336')

    bars = ax_rank.barh(labels, values, color=bar_colors, alpha=0.8, height=0.6)
    ax_rank.axvline(0, color='black', lw=1, alpha=0.6)

    for bar, val in zip(bars, values):
        x_pos = val + 1 if val >= 0 else val - 1
        ha = 'left' if val >= 0 else 'right'
        ax_rank.text(x_pos, bar.get_y() + bar.get_height() / 2,
                     f'{val:+.0f}%', va='center', ha=ha,
                     fontsize=7.5, fontweight='bold')

    ax_rank.set_title('Classement performance depuis le début (%)',
                      fontweight='bold', fontsize=10)
    ax_rank.set_xlabel('Performance cumulée (%)')
    ax_rank.grid(alpha=0.2, axis='x')
    ax_rank.spines['top'].set_visible(False)
    ax_rank.spines['right'].set_visible(False)

    plt.suptitle(
        f"🎬 Animation CAC 40 — {str(dates[i - 1])[:10]}  |  "
        f"{nom_x} ({v_x:.0f}) vs {nom_y} ({v_y:.0f})",
        fontsize=13, fontweight='bold', y=1.01
    )

    return fig, z_now, v_x, v_y, pnl_now, pos_label


# ── Affichage statique initial ────────────────────────────
if not start:
    fig_init, _, _, _, _, _ = draw_frame(len(dates) - 1)
    chart.pyplot(fig_init)
    plt.close()
    st.info("👆 Clique sur **▶️ Lancer** pour démarrer l'animation !")

# ── Animation ─────────────────────────────────────────────
if start:
    for i in range(MIN_W + 1, len(dates), pas):
        fig, z_now, v_x, v_y, pnl_now, pos_label = draw_frame(i)

        m_date.metric("📅 Date", str(dates[i - 1])[:10])
        m_px.metric(f"{ticker_x}", f"{v_x:.1f}")
        m_py.metric(f"{ticker_y}", f"{v_y:.1f}")
        m_z.metric("Z-score", f"{z_now:+.3f}σ")
        m_pnl.metric("P&L", f"{pnl_now:+.3f} €")

        chart.pyplot(fig)
        plt.close()
        time.sleep(delay)

    st.balloons()
    st.success("✅ Animation terminée !")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nb trades", metriques.get('nb_trades', '—'))
    c2.metric("Win rate", f"{metriques.get('win_rate', '—')}%")
    c3.metric("Sharpe", metriques.get('sharpe', '—'))
    c4.metric("P&L total", f"{metriques.get('pnl_total', '—')} €")
