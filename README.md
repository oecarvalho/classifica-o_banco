# Previsão de Adesão a Investimento em Campanha de Marketing Bancário

Projeto de estudo de **Machine Learning** (classificação) para prever quais clientes de um banco tendem a aderir a um investimento oferecido em uma campanha de marketing.

## Objetivo

A partir de dados de campanhas anteriores, identificar padrões entre os clientes e classificar cada um como possível aderente ou não, ajudando o banco a decidir quem contatar.

## Dados

A base tem **1.268 clientes**, sem valores nulos. Desses, 502 (39,6%) aderiram ao investimento.

| Coluna | Descrição |
|---|---|
| `idade` | Idade do cliente |
| `estado_civil` | Casado(a), solteiro(a) ou divorciado(a) |
| `escolaridade` | Fundamental, médio ou superior |
| `inadimplencia` | Se o cliente está inadimplente |
| `saldo` | Saldo em conta |
| `fez_emprestimo` | Se o cliente fez empréstimo |
| `tempo_ult_contato` | Tempo do último contato |
| `numero_contatos` | Número de contatos feitos |
| `aderencia_investimento` | **Variável alvo:** se aderiu ou não |

## Tecnologias

- Python (Google Colab)
- pandas
- Plotly Express
- scikit-learn
- Matplotlib
- Pickle

## Etapas do projeto

1. **Análise exploratória:** histogramas e boxplots comparando quem aderiu e quem não aderiu.
2. **Preparação dos dados:** One-Hot Encoding nas variáveis categóricas e Label Encoding na variável alvo.
3. **Divisão dos dados:** 75% para treino e 25% para teste, com estratificação.
4. **Modelagem:**
   - Dummy Classifier, como linha de base
   - Árvore de Decisão, com profundidade máxima 3
   - KNN, com normalização Min-Max
5. **Salvamento do modelo:** codificador e árvore salvos com Pickle.

## Principais insights

- **Tempo do último contato** é o fator mais forte: a mediana é 453 entre quem aderiu e 179 entre quem não aderiu.
- Clientes **sem empréstimo** aderem mais (41,8%) do que os que têm (25,3%).
- A adesão é maior entre clientes com **ensino superior** (46,7%) do que com fundamental (33,2%).
- **Solteiros e divorciados** (cerca de 45%) aderem mais que casados (35,6%).
- O **saldo mediano** dos aderentes é maior (R$ 700 contra R$ 411).
- Quem aderiu teve, em média, **menos contatos** (2,3 contra 3,0).

## Resultados

| Modelo | Acurácia no teste |
|---|---|
| Dummy (linha de base) | 60,3% |
| KNN | 68,8% |
| **Árvore de Decisão (profundidade 3)** | **71,6%** |

A primeira árvore, sem limite de profundidade, teve 100% de acurácia no treino e 66,6% no teste. Ao limitar a profundidade, o resultado no teste subiu para 71,6%, e esse foi o modelo escolhido.

## Como executar

1. Instale as dependências:

   ```bash
   pip install pandas plotly scikit-learn matplotlib notebook
   ```

2. Abra o arquivo `modelo_classificacao.ipynb` no Jupyter ou no Google Colab.
3. Ajuste o caminho do arquivo `marketing_investimento.csv` na leitura dos dados.
4. Ajuste também os caminhos `/content/...` na leitura dos arquivos `.pkl`, caso não use o Colab.
5. Execute as células em ordem.

## Usando o modelo salvo

```python
import pandas as pd

one_hot = pd.read_pickle('modelo_onehotenc.pkl')
arvore = pd.read_pickle('modelo_arvore.pkl')

novo_cliente = pd.DataFrame({
    'idade': [45],
    'estado_civil': ['solteiro (a)'],
    'escolaridade': ['superior'],
    'inadimplencia': ['nao'],
    'saldo': [23040],
    'fez_emprestimo': ['nao'],
    'tempo_ult_contato': [800],
    'numero_contatos': [4]
})

arvore.predict(one_hot.transform(novo_cliente))  # array([1]): 1 = aderiu, 0 = não aderiu
```
