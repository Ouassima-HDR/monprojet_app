import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px

# -------------------------------------------------------------
# 🎨 Configuration de la page
st.set_page_config(page_title="Optimisation de Portefeuille", layout="wide")

# -------------------------------------------------------------
# 🔖 Dictionnaire des entreprises (Ticker : Nom complet)
COMPANIES = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "GOOGL": "Alphabet Inc. (Google)",
    "AMZN": "Amazon.com Inc.",
    "TSLA": "Tesla Inc.",
    "META": "Meta Platforms (Facebook)",
    "NVDA": "NVIDIA Corporation",
    "NFLX": "Netflix Inc.",
    "INTC": "Intel Corporation",
    "AMD": "Advanced Micro Devices",
}

# -------------------------------------------------------------
# 🧭 Sidebar — paramètres d'analyse
st.sidebar.title("⚙️ Paramètres d'analyse")

st.sidebar.header("Sélection des actions")

# ✅ Afficher noms complets + ticker dans la liste
options = [f"{name} ({ticker})" for ticker, name in COMPANIES.items()]
default_selection = [options[0], options[1], options[2]]

selected_display = st.sidebar.multiselect(
    "Sélectionnez vos entreprises :", options, default=default_selection
)

# Extraire uniquement les tickers (ce qui est entre parenthèses)
selected_tickers = [item.split("(")[-1].replace(")", "") for item in selected_display]

# Champ libre pour ajouter d'autres tickers
custom_tickers = st.sidebar.text_input(
    " Ajouter d'autres tickers",
    placeholder="Ex : NVDA, META, NFLX"
)
if custom_tickers:
    extra = [t.strip().upper() for t in custom_tickers.split(",") if t.strip()]
    selected_tickers.extend(extra)
    selected_tickers = list(set(selected_tickers))

st.sidebar.header("Période d’analyse")
start_date = st.sidebar.date_input("Date de début", pd.to_datetime("2023-01-01"))
end_date = st.sidebar.date_input("Date de fin", pd.to_datetime("2025-01-01"))

# -------------------------------------------------------------
# 🧠 Titre principal
st.title("Optimisation de Portefeuille")
st.markdown("Analyse, simulation et optimisation financière interactive")

# -------------------------------------------------------------
# 📥 Téléchargement des données
st.subheader("Téléchargement des données")

try:
    data_raw = yf.download(selected_tickers, start=start_date, end=end_date)

    # ✅ Vérification flexible des colonnes
    if isinstance(data_raw.columns, pd.MultiIndex):
        if "Adj Close" in data_raw.columns.get_level_values(0):
            data = data_raw["Adj Close"]
        elif "Close" in data_raw.columns.get_level_values(0):
            data = data_raw["Close"]
        else:
            st.error("Impossible de trouver 'Adj Close' ou 'Close' dans les données téléchargées.")
            st.stop()
    else:
        if "Adj Close" in data_raw.columns:
            data = data_raw["Adj Close"].to_frame()
        elif "Close" in data_raw.columns:
            data = data_raw["Close"].to_frame()
        else:
            st.error("Impossible de trouver 'Adj Close' ou 'Close' dans les données téléchargées.")
            st.stop()

    st.success("Données téléchargées avec succès !")

except Exception as e:
    st.error(f"Erreur de téléchargement : {e}")
    st.stop()

# -------------------------------------------------------------
# 📈 Graphique de l’évolution des prix
st.subheader("Évolution des prix des actions")
fig_prices = px.line(
    data,
    x=data.index,
    y=data.columns,
    labels={"value": "Prix ($)", "variable": "Ticker"},
    title="Évolution des prix"
)
st.plotly_chart(fig_prices, use_container_width=True)

# -------------------------------------------------------------
# 📊 Matrice de corrélation
st.subheader("Matrice de corrélation des rendements")
returns = data.pct_change().dropna()
corr_matrix = returns.corr()
fig_corr = px.imshow(
    corr_matrix,
    text_auto=True,
    color_continuous_scale="RdBu_r",
    title="Corrélation entre les actions"
)
st.plotly_chart(fig_corr, use_container_width=True)

# -------------------------------------------------------------
# 💰 Optimisation du portefeuille
st.subheader("Optimisation du portefeuille")

mean_returns = returns.mean()
cov_matrix = returns.cov()
num_portfolios = 20000
rf_rate = 0.02

results = np.zeros((3, num_portfolios))
weights_record = []

for i in range(num_portfolios):
    weights = np.random.random(len(selected_tickers))
    weights /= np.sum(weights)
    weights_record.append(weights)
    portfolio_return = np.sum(mean_returns * weights) * 252
    portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix * 252, weights)))
    results[0, i] = portfolio_return
    results[1, i] = portfolio_std
    results[2, i] = (portfolio_return - rf_rate) / portfolio_std

max_sharpe_idx = np.argmax(results[2])
optimal_weights = weights_record[max_sharpe_idx]
optimal_return = results[0, max_sharpe_idx]
optimal_volatility = results[1, max_sharpe_idx]
optimal_sharpe = results[2, max_sharpe_idx]

col1, col2, col3 = st.columns(3)
col1.metric("Rendement attendu optimal", f"{optimal_return:.2%}")
col2.metric("Risque (volatilité)", f"{optimal_volatility:.2%}")
col3.metric("Ratio de Sharpe", f"{optimal_sharpe:.2f}")

# -------------------------------------------------------------
# 📊 Répartition des poids
weights_df = pd.DataFrame({
    "Entreprise": [COMPANIES.get(t, t) for t in selected_tickers],
    "Ticker": selected_tickers,
    "Poids (%)": [w * 100 for w in optimal_weights]
})
fig_weights = px.pie(weights_df, values="Poids (%)", names="Entreprise", title="Répartition optimale des poids")
st.plotly_chart(fig_weights, use_container_width=True)

# -------------------------------------------------------------
#  Téléchargement CSV
csv = weights_df.to_csv(index=False).encode('utf-8')
st.download_button(
    " Télécharger les poids optimaux (CSV)",
    data=csv,
    file_name="poids_portefeuille.csv",
    mime="text/csv"
)

# -------------------------------------------------------------
# ✅ Pied de page
st.markdown("---")
st.markdown(" Réalisé avec par **Ouassima EL HADRI** — *Optimisation Financière IA*")
