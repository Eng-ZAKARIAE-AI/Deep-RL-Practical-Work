import time
import numpy as np
import gymnasium as gym
from database.connection import get_db_connection
from src.agent import DQNAgent
from src.environment import make_env

def train():
    print("🚀 Démarrage de l'entraînement dans le conteneur Backend...")
    
    # Attente dynamique pour s'assurer que MySQL est prêt dans Docker
    conn = None
    for i in range(10):
        conn = get_db_connection()
        if conn: 
            break
        print(f"[{i+1}/10] En attente de la base de données MySQL...")
        time.sleep(3)

    if not conn:
        print("❌ Impossible de se connecter à la BDD. L'entraînement s'arrête.")
        return

    env = make_env("CartPole-v1")
    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    agent = DQNAgent(state_size, action_size)
    
    episodes = 100
    target_update_frequency = 10
    
    cursor = conn.cursor()
    
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.remember(state, action, reward, next_state, done)
            agent.learn()
            state = next_state
            total_reward += reward
            
        if episode % target_update_frequency == 0:
            agent.update_target_network()
            
        print(f"Épisode {episode} : Score = {total_reward}, Epsilon = {agent.epsilon:.2f}")
        
        try:
            cursor.execute(
                "INSERT INTO training_logs (run_name, episode, reward) VALUES (%s, %s, %s)",
                ("Dueling_Double_DQN_CartPole", episode, float(total_reward))
            )
            conn.commit()
        except Exception as e:
            print(f"Erreur lors de l'insertion en BDD : {e}")
            
    conn.close()
    env.close()
    print("✅ Entraînement terminé ! Les scores sont en BDD.")

if __name__ == "__main__":
    train()
