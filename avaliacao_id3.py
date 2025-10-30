import pandas as pd
import random
from id3 import construir_arvore, prever

# Carregar dataset
df = pd.read_csv("NPHA-doctor-visits.csv")

# Definir atributo alvo (a última coluna do dataset)
atributo_alvo = df.columns[-1]

# Converter valores para string (compatível com a implementação atual)
for col in df.columns:
    df[col] = df[col].astype(str)

# Embaralhar o dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Dividir em treino (80%) e teste (20%)
tamanho_treino = int(0.8 * len(df))
df_treino = df[:tamanho_treino]
df_teste = df[tamanho_treino:]

# Construir árvore com o conjunto de treino
atributos = [col for col in df_treino.columns if col != atributo_alvo]
arvore = construir_arvore(df_treino, atributos, atributo_alvo)

# Avaliar no conjunto de teste
acertos = 0
for _, linha in df_teste.iterrows():
    entrada = {col: linha[col] for col in df.columns if col != atributo_alvo}
    previsao = prever(arvore, entrada)
    real = linha[atributo_alvo]
    if previsao == real:
        acertos += 1

acuracia = acertos / len(df_teste)

print(f"\n🌲 Avaliação do modelo ID3:")
print(f"Total de instâncias de teste: {len(df_teste)}")
print(f"Acertos: {acertos}")
print(f"Acurácia: {acuracia:.2%}")



# Visualização gráfica da árvore
import matplotlib.pyplot as plt
import networkx as nx

def desenhar_arvore(arvore, nome_arquivo="arvore_id3.png"):
    G = nx.DiGraph()

    def adicionar_nos(no, pai=None, label_pai=None):
        if isinstance(no, dict):
            for atributo, filhos in no.items():
                for valor, sub_no in filhos.items():
                    nome_no = f"{atributo}={valor}"
                    G.add_node(nome_no, label=atributo)
                    if pai:
                        G.add_edge(pai, nome_no, label=label_pai)
                    adicionar_nos(sub_no, nome_no, valor)
        else:
            nome_no = f"Classe: {no}"
            G.add_node(nome_no)
            if pai:
                G.add_edge(pai, nome_no, label=label_pai)

    adicionar_nos(arvore)

    pos = nx.spring_layout(G, k=1.2, iterations=50)
    nx.draw(G, pos, with_labels=True, node_size=1500, node_color="lightblue", font_size=8, font_weight="bold", arrows=True)
    plt.title("Árvore de Decisão ID3 (visualização simplificada)")
    plt.show()

# Desenhar a árvore gerada
desenhar_arvore(arvore)
