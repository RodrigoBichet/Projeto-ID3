import pandas as pd
from id3 import construir_arvore, prever

# ==========================================================
# Aplicação simples do algoritmo ID3 ao dataset NPHA
# ==========================================================

# 1. Carregar o CSV
dados = pd.read_csv("NPHA-doctor-visits.csv")

# 2. Definir o atributo alvo
alvo = "Number of Doctors Visited"

# 3. Selecionar alguns atributos persentes no CSVf
atributos = ["Age", "Phyiscal Health", "Mental Health"]

# 4. Exibir um resumo dos atributos + alvo
print("Atributos utilizados no treinamento:")
print(atributos + [alvo])
print("\nPrimeiras linhas do dataset (com alvo):")
print(dados[atributos + [alvo]].head())

# 5. Tratar valores ausentes (preencher com valor mais comum)
for coluna in atributos + [alvo]:
    if dados[coluna].isnull().any():
        dados[coluna].fillna(dados[coluna].mode()[0], inplace=True)

# 6. Converter tudo para texto (caso tenha números)
for coluna in atributos + [alvo]:
    dados[coluna] = dados[coluna].astype(str)

# 7. Treinar o modelo
arvore = construir_arvore(dados, atributos, alvo)

print("\nÁrvore gerada (estrutura simplificada):")
print(arvore)

# 8. Testar uma previsão simples (exemplo fictício)
exemplo = {"Age": "2", "Phyiscal Health": "3", "Mental Health": "2"}
resultado = prever(arvore, exemplo)

print("\nExemplo de previsão:")
print(exemplo)
print("Resultado previsto:", resultado)
