# 🤖 Deep Reinforcement Learning : Dueling Double DQN
**Architecture AI Engineer Complète (Docker, MySQL, PyTorch, Streamlit)**

Ce projet présente une implémentation avancée de l'algorithme **DQN (Deep Q-Network)** et de ses variantes, conçue pour démontrer une maîtrise complète du cycle de développement d'un agent de Reinforcement Learning, de l'architecture neuronale au déploiement conteneurisé.

---

## 🚀 Guide d'Évaluation (Pour le Professeur)

Pour évaluer le projet de manière interactive, suivez ces étapes :

1.  **Lancement de l'infrastructure :**
    ```bash
    docker-compose up --build
    ```
    *Cette commande initialise la base de données MySQL, installe les dépendances PyTorch et lance le dashboard Streamlit.*

2.  **Accès au Dashboard :**
    Ouvrez votre navigateur sur : [**http://localhost:8501**](http://localhost:8501)

3.  **Interaction Live :**
    - Cliquez sur le bouton **"🚀 Lancer l'Entraînement"** pour démarrer l'agent Dueling Double DQN sur l'environnement *CartPole-v1*.
    - Utilisez le bouton **"🔄 Rafraîchir"** pour observer l'agent apprendre en temps réel (les données sont extraites dynamiquement de la base de données MySQL).

---

## 🧠 Caractéristiques Techniques de l'Agent

L'agent implémenté est une version hybride "state-of-the-art" combinant :

-   **Dueling DQN** : Architecture à deux flux (Value & Advantage) pour une meilleure estimation de la valeur des états.
-   **Double DQN** : Découplage de la sélection et de l'évaluation des actions pour supprimer le biais de surestimation.
-   **Experience Replay** : Utilisation d'un buffer de mémoire circulaire pour stabiliser l'apprentissage.
-   **Target Network** : Utilisation d'un réseau cible mis à jour périodiquement pour éviter les oscillations.

---

## 🏗️ Architecture du Système

Le projet est structuré selon les standards d'ingénierie logicielle IA :

-   **Frontend (`/frontend`)** : Dashboard Streamlit permettant le pilotage de l'entraînement et la visualisation des métriques.
-   **Backend (`/backend`)** :
    -   `src/agent.py` : Logique de l'agent RL.
    -   `src/network.py` : Architecture neuronale PyTorch.
    -   `train.py` : Script d'entraînement géré comme un processus asynchrone.
-   **Database (`/backend/database`)** : Persistance des scores et logs d'entraînement via MySQL.
-   **Infrastructure** : Orchestration multi-conteneurs avec Docker Compose.

---

## 📊 Visualisation des Résultats

Les performances sont stockées dans la table `training_logs` et visualisables sous forme de courbes d'apprentissage live sur le dashboard. L'objectif sur CartPole est d'atteindre un score de **500** (stabilité maximale).

---
*Projet réalisé dans le cadre du module Deep Reinforcement Learning.*
