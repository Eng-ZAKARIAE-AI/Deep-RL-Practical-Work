# 🎓 Cours : Deep Reinforcement Learning & Architecture AI Engineer

Ce document synthétise les concepts théoriques du cours et leur application pratique dans ce projet, en s'appuyant sur les ressources de [Daba Siham - DeepRL](https://daba-siham.github.io/DeepRL/).

---

## 1. Fondamentaux du Reinforcement Learning (RL)

Le RL est un domaine de l'IA où un **Agent** apprend à prendre des décisions dans un **Environnement** pour maximiser une **Récompense** cumulative.

### Concepts Clés :
- **État (s)** : La situation actuelle de l'agent (ex: position du pendule dans CartPole).
- **Action (a)** : Ce que l'agent décide de faire (ex: gauche ou droite).
- **Récompense (r)** : Feedback immédiat reçu après une action.
- **Politique (π)** : La stratégie que l'agent suit pour choisir ses actions.
- **Processus de Décision de Markov (MDP)** : Le cadre mathématique du RL défini par le tuple $(S, A, P, R, \gamma)$.

---

## 2. Du Q-Learning au Deep Q-Network (DQN)

### Q-Learning Classique
On cherche à apprendre la fonction $Q(s, a)$, qui représente la valeur attendue de prendre l'action $a$ dans l'état $s$. 
L'équation de Bellman est au cœur de cet apprentissage :
$Q(s, a) = R + \gamma \max_{a'} Q(s', a')$

### Deep Q-Network (DQN)
Dans des environnements complexes, la table Q devient trop grande. On utilise alors un **Réseau de Neurones** pour approximer la fonction $Q$.
**Deux techniques majeures introduites par DeepMind :**
1. **Experience Replay** : Stocke les transitions $(s, a, r, s')$ dans une mémoire pour casser la corrélation entre les données consécutives.
2. **Target Network** : Utilise un deuxième réseau (fixe temporairement) pour calculer les cibles, stabilisant ainsi l'apprentissage.

---

## 3. Variantes Avancées : Analyse Comparative

Pour mieux comprendre l'évolution des algorithmes, voici un tableau comparatif des variantes implémentées :

| Caractéristique | Vanilla DQN | Double DQN | Dueling DQN | **Notre Version Finale** |
| :--- | :---: | :---: | :---: | :---: |
| **Sélection d'Action** | Réseau Cible | Réseau Politique | Réseau Cible | **Réseau Politique** |
| **Évaluation (Score)** | Réseau Cible | Réseau Cible | Réseau Cible | **Réseau Cible** |
| **Architecture Réseau** | MLP Standard | MLP Standard | Double Flux (V & A) | **Double Flux (V & A)** |
| **Problème Résolu** | Instabilité | Surestimation des Q-values | États non-impactants | **Optimisation Globale** |

### 🔍 Pourquoi comparer ?
- **Q-Learning vs Deep Q-Learning** : Le Q-Learning classique utilise une table (impossible pour des états continus), tandis que le Deep Q-Learning utilise un approximateur universel (le réseau de neurones).
- **Double DQN vs DQN** : En utilisant le réseau de politique pour *choisir* l'action et le réseau cible pour l' *évaluer*, on évite que l'agent ne devienne trop "optimiste" sur des actions médiocres.
- **Dueling vs DQN** : Le Dueling est particulièrement efficace quand de nombreuses actions n'ont aucun effet sur l'état futur, car il apprend la valeur de l'état indépendamment des actions.

---

## 4. Comparaison des Architectures d'Infrastructure

| Aspect | Développement Local Classique | Architecture Docker (Notre Choix) |
| :--- | :--- | :--- |
| **Installation** | Manuelle (pip install...) | Automatisée (`docker-compose up`) |
| **Base de Données** | Souvent SQLite ou Fichiers | Serveur MySQL Dédié |
| **Isolation** | Risque de conflits de versions | Isolation Totale par Conteneur |
| **Dashboard** | Script local séparé | Service Web intégré et lié à la BDD |
| **Portabilité** | "Ça marche sur ma machine" | Marche partout avec Docker |

---

## 4. Architecture Infrastructure (Docker & DevOps)

Pour un AI Engineer, la production compte autant que l'algorithme.

### Pourquoi Docker ?
- **Reproductibilité** : Garantit que le code tourne de la même manière sur votre machine et celle du professeur.
- **Isolation** : Sépare les bibliothèques (PyTorch, Streamlit) du système hôte.

### Analyse du `docker-compose.yml`
Le projet utilise trois piliers :
1. **MySQL (db)** : Persistance des données. On ne perd pas les résultats si le conteneur s'arrête.
2. **Streamlit (app)** : Interface utilisateur pour le monitoring.
3. **Volume Mapping** : Permet de modifier le code en local et de voir les changements dans Docker instantanément sans tout reconstruire.

---

## 5. Guide de l'Apprenant : CartPole-v1
L'objectif dans cet environnement est de maintenir un pendule en équilibre sur un chariot.
- **Succès** : Score de 500.
- **Échec** : Le pendule tombe ou le chariot sort des limites.
- **Observation** : 4 valeurs (position, vitesse, angle, vitesse angulaire).

---
*Ce document sert de base de révision pour l'examen pratique et théorique.*
