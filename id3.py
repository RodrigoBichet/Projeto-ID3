import math
import pandas as pd

# ==========================================================
# Implementação bem simples do algoritmo ID3
# Feita para aprendizado — não usa bibliotecas prontas
# ==========================================================

def calcular_entropia(coluna):
    """Calcula a entropia (grau de desordem) de uma coluna"""
    valores = coluna.value_counts(normalize=True)
    entropia = 0
    for p in valores:
        entropia -= p * math.log2(p)
    return entropia

def ganho_informacao(dados, atributo, alvo):
    """Calcula o ganho de informação de um atributo"""
    entropia_inicial = calcular_entropia(dados[alvo])
    valores_unicos = dados[atributo].unique()

    entropia_condicional = 0
    for valor in valores_unicos:
        subconjunto = dados[dados[atributo] == valor]
        proporcao = len(subconjunto) / len(dados)
        entropia_condicional += proporcao * calcular_entropia(subconjunto[alvo])

    ganho = entropia_inicial - entropia_condicional
    return ganho

def construir_arvore(dados, atributos, alvo):
    """Constrói a árvore de decisão de forma recursiva"""
    # Se todos os exemplos têm o mesmo valor no alvo → nó folha
    if len(dados[alvo].unique()) == 1:
        return dados[alvo].iloc[0]

    # Se não há mais atributos, retorna o valor mais comum
    if len(atributos) == 0:
        return dados[alvo].mode()[0]

    # Escolhe o atributo com maior ganho de informação
    ganhos = {}
    for atributo in atributos:
        ganhos[atributo] = ganho_informacao(dados, atributo, alvo)

    melhor_atributo = max(ganhos, key=ganhos.get)

    arvore = {melhor_atributo: {}}

    for valor in dados[melhor_atributo].unique():
        subconjunto = dados[dados[melhor_atributo] == valor]
        if subconjunto.empty:
            arvore[melhor_atributo][valor] = dados[alvo].mode()[0]
        else:
            novos_atributos = [a for a in atributos if a != melhor_atributo]
            arvore[melhor_atributo][valor] = construir_arvore(subconjunto, novos_atributos, alvo)

    return arvore

def prever(arvore, exemplo):
    """Percorre a árvore e faz a previsão"""
    if not isinstance(arvore, dict):
        return arvore

    atributo = list(arvore.keys())[0]
    valor = exemplo.get(atributo)

    if valor not in arvore[atributo]:
        return None
    return prever(arvore[atributo][valor], exemplo)
