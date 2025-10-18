import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# 🎯 Configuration de la page
# ----------------------------
st.set_page_config(page_title="Optimisation de Portefeuille", layout="wide")

st.markdown("""
    <h1 style='text-align:center; color:#4CAF50;'>💹 Application d’Optimisation de Portefeuille</h1>
    <p style='text-align:center;'>Analyse, simulation et optimisation financière interactive 📊</p>
    <hr>
""", unsafe_allow_html=True)

# ----------------------------
# 🧩 Sélection des actions
# ----------------------------
st.subheader("📊 Sélectionnez les actions à inclure dans le portefeuille :")

actions = st.multiselect(
    "Choisissez les symboles boursiers :",
    ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "NFLX", "JPM", "V"],
    default=["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
)

# ----------------------------
# 📅 Période d’analyse
# ----------------------------
date_debut = st.text_input("📅 Date de début :", "2023/01/01")
date_fin = st.text_input("📅 Date de fin :", "2025/01/01")

# ----------------------------
# 🚀 Analyse du portefeuille
# ----------------------------
if st.button("🔍 Analyser le portefeuille"):
    if not actions:
        st.error("⚠️ Veuillez sélectionner au moins une action.")
        st.stop()

    st.info("Téléchargement des données en cours... ⏳")

    donnees = yf.download(actions, start=date_debut, end=date_fin)

    # ✅ Gestion des cas où aucune donnée n'est trouvée
    if donnees.empty:
        st.error("❌ Aucune donnée téléchargée. Vérifie les symboles ou la période.")
        st.stop()

    # ✅ Correction du bug 'Adj Close'
    if isinstance(donnees.columns, pd.MultiIndex):
        if "Adj Close" in donnees.columns.levels[0]:
            donnees = donnees["Adj Close"]
        elif "Close" in donnees.columns.levels[0]:
            donnees = donnees["Close"]
        else:
            st.error("❌ Données non valides : colonnes 'Adj Close' ou 'Close' absentes.")
            st.stop()
    else:
        if "Adj Close" in donnees.columns:
            donnees = donnees["Adj Close"]
        elif "Close" in donnees.columns:
            donnees = donnees["Close"]
        else:
            st.error("❌ Données non valides : colonnes 'Adj Close' ou 'Close' absentes.")
            st.stop()

    # ----------------------------
    # 📈 Graphique des prix
    # ----------------------------
    st.subheader("📉 Évolution des prix des actions")
    st.line_chart(donnees)

    # ----------------------------
    # 📊 Rendements journaliers
    # ----------------------------
    rendements = donnees.pct_change().dropna()

    if rendements.empty:
        st.error("❌ Les rendements sont vides. Impossible de continuer.")
        st.stop()

    st.subheader("📊 Matrice de corrélation des rendements")
    st.dataframe(rendements.corr())

    # ----------------------------
    # 💰 Simulation de portefeuilles
    # ----------------------------
    st.subheader("💰 Optimisation du portefeuille")

    nb_portefeuilles = 3000
    rendements_esp = rendements.mean() * 252
    cov = rendements.cov() * 252

    performances = []
    for _ in range(nb_portefeuilles):
        poids = np.random.random(len(actions))
        poids /= np.sum(poids)
        rendement_portefeuille = np.dot(poids, rendements_esp)
        volatilite_portefeuille = np.sqrt(np.dot(poids.T, np.dot(cov, poids)))
        ratio_sharpe = rendement_portefeuille / volatilite_portefeuille if volatilite_portefeuille > 0 else np.nan
        performances.append([rendement_portefeuille, volatilite_portefeuille, ratio_sharpe, poids])

    df_perf = pd.DataFrame(performances, columns=["Rendement", "Volatilité", "Sharpe", "Poids"]).dropna()

    if df_perf.empty:
        st.error("❌ Impossible de calculer les portefeuilles (données insuffisantes).")
        st.stop()

    # ----------------------------
    # 🌟 Portefeuille optimal
    # ----------------------------
    idx_optimal = df_perf["Sharpe"].idxmax()
    if pd.isna(idx_optimal):
        st.error("❌ Aucun portefeuille optimal trouvé (ratio Sharpe non défini).")
        st.stop()

    meilleur_portefeuille = df_perf.loc[idx_optimal]

    st.success("🌟 Portefeuille optimal trouvé !")
    st.write(f"**Rendement attendu :** {meilleur_portefeuille['Rendement']:.2%}")
    st.write(f"**Volatilité :** {meilleur_portefeuille['Volatilité']:.2%}")
    st.write(f"**Ratio de Sharpe :** {meilleur_portefeuille['Sharpe']:.2f}")

    # ----------------------------
    # 🥧 Répartition des poids
    # ----------------------------
    st.subheader("📊 Répartition optimale des poids")
    poids_series = pd.Series(meilleur_portefeuille["Poids"], index=actions)
    st.dataframe(poids_series)
    fig, ax = plt.subplots()
    ax.pie(poids_series, labels=actions, autopct="%1.1f%%", startangle=90)
    ax.axis("equal")
    st.pyplot(fig)

    # ----------------------------
    # 📈 Frontière efficiente
    # ----------------------------
    st.subheader("📈 Frontière efficiente (Rendement vs Volatilité)")
    fig2, ax2 = plt.subplots()
    scatter = ax2.scatter(df_perf["Volatilité"], df_perf["Rendement"], c=df_perf["Sharpe"], cmap="viridis")
    ax2.scatter(meilleur_portefeuille["Volatilité"], meilleur_portefeuille["Rendement"], c="red", s=100, label="Portefeuille optimal")
    ax2.set_xlabel("Volatilité")
    ax2.set_ylabel("Rendement attendu")
    ax2.legend()
    plt.colorbar(scatter, label="Ratio de Sharpe")
    st.pyplot(fig2)

    # ----------------------------
    # 💾 Téléchargement CSV
    # ----------------------------
    st.subheader("📥 Télécharger les résultats")
    st.download_button(
        label="💾 Télécharger les performances (CSV)",
        data=df_perf.to_csv().encode('utf-8'),
        file_name="resultats_portefeuille.csv",
        mime="text/csv"
    )

    st.download_button(
        label="💾 Télécharger les poids optimaux (CSV)",
        data=poids_series.to_csv().encode('utf-8'),
        file_name="poids_portefeuille_optimal.csv",
        mime="text/csv"
    )
