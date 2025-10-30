#  Implementação do Algoritmo ID3 em Python – Dataset NPHA

##  Descrição do Projeto

Este projeto tem como objetivo **implementar, do zero**, o algoritmo **ID3** (Iterative Dichotomiser 3) para **construção de árvores de decisão**, aplicando-o ao conjunto de dados **NPHA (National Poll on Healthy Aging)**, disponível no repositório **UCI Machine Learning Repository**.

A implementação foi feita **sem o uso de bibliotecas prontas de machine learning** (como `scikit-learn`), com o intuito de compreender o funcionamento interno da construção da árvore de decisão, o cálculo de entropia e o ganho de informação.

---

##  Estrutura do Projeto

```
ProjetoID3/
│
├── id3.py                  # Implementação do algoritmo ID3
├── main.py                 # Aplicação prática com o dataset NPHA
├── avaliacao_id3.py        # Avaliação de acurácia e visualização gráfica
├── NPHA-doctor-visits.csv  # Dataset utilizado
├── README.md               # Este arquivo
└── venv/                   # Ambiente virtual Python
```

---

##  Configuração do Ambiente

###  Criar o ambiente virtual

No terminal, dentro da pasta do projeto:

```bash
python -m venv venv
```

###  Ativar o ambiente virtual

**No Windows (CMD ou PowerShell):**

```bash
venv\Scripts\activate
```

> Caso apareça “O sistema não pode encontrar o caminho especificado”, verifique se você está na pasta correta do projeto.

**No Linux/macOS:**

```bash
source venv/bin/activate
```

###  Instalar dependências

Com o ambiente ativado, instale o Pandas e o Matplotlib:

```bash
pip install pandas matplotlib
```

---

##  Execução dos Scripts

###  Rodar o script principal (`main.py`)

Esse script lê o dataset, seleciona alguns atributos, trata valores ausentes e gera a árvore de decisão com o **atributo alvo** `Number of Doctors Visited`.

```bash
python main.py
```

**Saída esperada:**

-   Exibição das primeiras linhas do dataset (com o alvo incluído);
-   Estrutura simplificada da árvore gerada;
-   Exemplo de previsão com um conjunto de atributos fictícios.

---

###  Rodar o script de avaliação (`avaliacao_id3.py`)

Este script faz:

-   **Divisão treino/teste**;
-   **Cálculo de acurácia** do modelo;
-   **Visualização gráfica** da distribuição de acertos e erros.

```bash
python avaliacao_id3.py
```

A saída exibe:

-   Acurácia final do modelo;
-   Um gráfico de barras mostrando a comparação entre previsões corretas e incorretas.

---

##  Resultados Obtidos

A árvore gerada representa de forma hierárquica as decisões baseadas nos atributos **Age**, **Phyiscal Health** e **Mental Health**, indicando quantas vezes o paciente consultou o médico (target: _Number of Doctors Visited_).

O modelo demonstra bom comportamento com dados categorizados, mas é limitado quando há atributos numéricos contínuos ou grande quantidade de categorias únicas.

---

##  Principais Arquivos

### **id3.py**

Implementa funções:

-   `calcular_entropia()`
-   `ganho_informacao()`
-   `construir_arvore()`
-   `prever()`

Todas desenvolvidas **do zero**, apenas com `math` e `pandas`.

### **main.py**

Realiza:

-   Leitura e pré-processamento dos dados;
-   Treinamento da árvore;
-   Teste de previsão simples.

### **avaliacao_id3.py**

Inclui:

-   Avaliação quantitativa (acurácia);
-   Visualização dos resultados com `matplotlib`.

---

##  Considerações

O algoritmo ID3 foi implementado com sucesso, gerando uma árvore interpretável e de fácil visualização.  
Contudo, ele apresenta limitações como:

-   Dificuldade em lidar com atributos numéricos contínuos;
-   Propensão a overfitting com datasets muito pequenos;
-   Necessidade de discretização manual de valores.

Essas limitações podem ser amenizadas com algoritmos derivados como **C4.5** e **CART**, que introduzem técnicas mais robustas de divisão e poda.

---

##  Autor

**Rodrigo Leitzke Bichet**  
Mestrado em Ciência da Computação

