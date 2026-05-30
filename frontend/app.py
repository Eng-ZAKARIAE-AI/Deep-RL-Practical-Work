import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import subprocess
import database.connection

# Ajout du chemin du backend pour les imports
sys.path.append(os.path.abspath(os.path.join('backend')))

st.set_page_config(page_title="Deep RL Dashboard", page_icon="🤖", layout="wide")
st.title("🤖 Deep RL - Dashboard Ingénieur IA")
st.subheader("Suivi des performances et de la base de données MySQL via Docker")

# Fonction pour charger les données de la BDD
def load_data():
    conn = database.connection.get_db_connection()
    if conn:
        query = "SELECT episode, reward FROM training_logs WHERE run_name = 'Dueling_Double_DQN_CartPole' ORDER BY episode ASC"
        df = pd.read_sql(query, conn)
        conn.close()
        return df
    return pd.DataFrame(columns=['episode', 'reward'])

def start_training():
    # Lancement de l'entraînement en arrière-plan
    subprocess.Popen([sys.executable, "backend/train.py"])
    st.success("L'entraînement a été lancé en arrière-plan !")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📈 Métriques d'Apprentissage (Live)")
    
    if st.button("🚀 Lancer l'Entraînement"):
        start_training()
        
    data = load_data()
    if not data.empty:
        st.line_chart(data.set_index('episode'))
    else:
        st.info("Aucune donnée d'entraînement trouvée dans la base de données.")
        st.write("Cliquez sur le bouton ci-dessus pour démarrer.")

with col2:
    st.markdown("### 🎮 Visualisation de l'Agent")
    st.write("Démonstration de l'agent entraîné :")
    st.image("https://via.placeholder.com/400x300.png?text=Fichier+simulation.gif", use_column_width=True)

if st.button("🔄 Rafraîchir les données"):
    st.rerun()
