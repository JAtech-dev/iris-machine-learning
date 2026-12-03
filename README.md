# Classificador de Espécies de Flores (Dataset Iris)
Sobre o Projeto
Este repositório foi criado com o propósito de demonstrar a aplicação prática de conceitos de Lógica Computacional e Engenharia de Software no desenvolvimento de um modelo de Inteligência Artificial. O sistema tem como objetivo principal prever a espécie de uma flor do gênero Iris — sendo elas Setosa, Versicolor ou Virginica — utilizando exclusivamente as medidas de suas sépalas e pétalas. Para garantir a transparência do processo e registrar a evolução do aprendizado, todo o raciocínio lógico, os desafios encontrados durante a codificação e as soluções aplicadas estão documentados de forma aprofundada no arquivo relatorio.pdf, que acompanha este repositório.

# Metodologia de Desenvolvimento
A construção deste projeto não se limitou a simplesmente executar um algoritmo pronto, mas sim a seguir um fluxo estruturado e lógico de ciência de dados. Inicialmente, utilizamos o clássico e confiável Dataset Iris, que já vem nativamente na biblioteca scikit-learn e contém 150 amostras de flores. Para que o modelo pudesse ser avaliado de forma justa, os dados foram divididos em dois grupos: oitenta por cento para o treinamento do algoritmo e vinte por cento para testes práticos, evitando assim o problema de overfitting (quando o modelo "decora" os dados em vez de aprender o padrão). Em seguida, aplicamos uma etapa crucial chamada normalização, utilizando a ferramenta StandardScaler. Essa etapa garante que todas as medidas (sejam em centímetros ou milímetros) estejam na mesma escala matemática, impedindo que variáveis com números maiores confundam os cálculos do modelo. Para a classificação em si, optamos pelo algoritmo Random Forest (Floresta Aleatória). Essa escolha foi feita de forma consciente: em vez de utilizarmos redes neurais pesadas, o Random Forest cria diversas "árvores de decisão" independentes e realiza uma votação para chegar à resposta mais precisa. Ele é extremamente eficiente, rápido de treinar e ideal para lidar com dados tabulares. Por fim, o modelo recebe uma amostra de medidas, calcula as probabilidades para cada espécie e retorna o resultado final.

# Guia de Execução
Para que qualquer pessoa possa testar e validar o funcionamento deste modelo localmente, é necessário ter o Python instalado em sua máquina. O primeiro passo é abrir o terminal e instalar as bibliotecas que dão suporte ao código, executando o comando de instalação. Após a conclusão da instalação, basta navegar até a pasta onde o arquivo principal se encontra e executar o script. O terminal exibirá o carregamento dos dados, a mensagem de treinamento e, por fim, o resultado da previsão com as respectivas probabilidades, comprovando que a execução ocorreu com sucesso.

# 1. Instale as dependências necessárias
pip install scikit-learn numpy

# 2. Execute o arquivo principal
python flores.py

# Código-Fonte Completo
Abaixo está a implementação integral do script flores.py. O código foi comentado linha a linha para facilitar o entendimento de cada etapa do processo, desde a importação das bibliotecas até a emissão do resultado final no terminal.# íris-machine-learning
Modelo de Machine Learning para classificação de flores (Iris) com Python e Scikit-Learn.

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

# 3. Normalizar os dados para manter a mesma escala
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

# 4. Criar e treinar o modelo de Inteligência Artificial
print("Treinando o modelo...")
modelo = RandomForestClassifier(random_state=42)
modelo.fit(X_train_norm, y_train)

# 5. Fazer uma previsão com uma nova amostra de medidas
amostra_nova = np.array([[5.1, 3.5, 1.4, 0.2]]) 
amostra_norm = scaler.transform(amostra_nova)

predicao = modelo.predict(amostra_norm)
probabilidades = modelo.predict_proba(amostra_norm)

# 6. Mostrar o resultado final no terminal
especie_prevista = iris.target_names[predicao[0]]
print("\n--- RESULTADO ---")
print(f"Espécie prevista: {especie_prevista}")
print(f"Probabilidades  : {probabilidades[0]}")
