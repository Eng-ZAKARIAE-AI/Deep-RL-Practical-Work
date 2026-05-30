import mysql.connector
import os

def get_db_connection():
    """Connexion configurée pour le réseau Docker"""
    try:
        connection = mysql.connector.connect(
            host=os.getenv('DB_HOST', 'localhost'),
            user=os.getenv('DB_USER', 'root'),
            password=os.getenv('DB_PASSWORD', 'root'),
            database=os.getenv('DB_NAME', 'rl_project_db'),
            port=3306
        )
        return connection
    except mysql.connector.Error as e:
        print(f"Erreur de connexion MySQL : {e}")
        return None
