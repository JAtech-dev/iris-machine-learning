import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# 1. Carregar o dataset de flores (Iris)
print("Carregando os dados das flores...")
iris = load_iris()
X = iris.data
y = iris.target

# 2. Separar os dados em treino (80%) e teste (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Normalizar os dados (deixar todos na mesma escala)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

# 4. Criar e treinar o modelo de Inteligência Artificial
# Usando Random Forest (mais leve e rápido que TensorFlow)
print("Treinando o modelo...")
modelo = RandomForestClassifier(random_state=42)
modelo.fit(X_train_norm, y_train)

# 5. Fazer uma previsão com uma amostra nova
# Essas são as medidas: comprimento da pétala, largura da pétala, etc.
amostra_nova = np.array([[5.1, 3.5, 1.4, 0.2]]) 
amostra_norm = scaler.transform(amostra_nova)

# Fazendo a previsão
predicao = modelo.predict(amostra_norm)
probabilidades = modelo.predict_proba(amostra_norm)

# 6. Mostrar o resultado no terminal
especie_prevista = iris.target_names[predicao[0]]
print("\n--- RESULTADO ---")
print(f"Espécie prevista: {especie_prevista}")
print(f"Probabilidades  : {probabilidades[0]}")
