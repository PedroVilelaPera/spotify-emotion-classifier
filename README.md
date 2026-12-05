# Spotify Emotion Classifier

> Aplicação web que utiliza características musicais para prever a emoção associada a uma música.

---

## ✦ Visão Geral

O **Spotify Emotion Classifier** é um projeto de classificação multiclasse desenvolvido em Python. A aplicação recebe atributos de uma música, processa os dados com os mesmos parâmetros utilizados no treinamento e apresenta a emoção prevista, acompanhada da distribuição de probabilidades.

---

## ⚡ Principais Funcionalidades

1. **Classificação de emoções**
   - Previsão entre seis classes: alegria, tristeza, raiva, amor, medo e surpresa.
   - Exibição da confiança associada à classe prevista.

2. **Personalização dos atributos**
   - Modo simples, com quatro características principais.
   - Modo avançado, com controle das onze variáveis utilizadas pelo modelo.

3. **Visualização dos resultados**
   - Gráfico com a probabilidade estimada para cada emoção.
   - Matrizes de confusão geradas durante a avaliação dos modelos.

4. **Comparação de algoritmos**
   - Treinamento e avaliação de K-Nearest Neighbors, Árvore de Decisão e HistGradientBoosting.
   - Seleção do modelo final com base no F1-Score ponderado.

---

## 🛠 Stack Tecnológica

- **Linguagem:** [Python](https://www.python.org/)
- **Aplicação Web:** [Streamlit](https://streamlit.io/)
- **Manipulação de Dados:** [Pandas](https://pandas.pydata.org/) e [NumPy](https://numpy.org/)
- **Machine Learning:** [Scikit-learn](https://scikit-learn.org/)
- **Visualização:** [Matplotlib](https://matplotlib.org/)
- **Dataset:** [200K Spotify Songs Light Dataset — Kaggle](https://www.kaggle.com/datasets/devdope/200k-spotify-songs-light-dataset)
- **Persistência dos Modelos:** [Joblib](https://joblib.readthedocs.io/)

---

## 🏗 Fluxo do Projeto

O projeto é dividido em duas etapas principais: treinamento e utilização do modelo.

1. **Treinamento (`treinar.py`):** obtém o dataset, realiza a limpeza e preparação dos dados, treina os algoritmos e avalia seus resultados.
2. **Exportação:** salva o melhor modelo, o scaler, o encoder e a lista de atributos na pasta `artefatos/`. As matrizes de confusão são salvas em `graficos/`.
3. **Classificação (`app.py`):** disponibiliza uma interface Streamlit para receber os atributos da música e executar a previsão com os artefatos salvos.

---

## 📁 Estrutura do Projeto

```text
.
├── artefatos/             # Modelo selecionado e objetos de pré-processamento
├── graficos/              # Matrizes de confusão dos modelos avaliados
├── app.py                 # Interface web e classificação
├── treinar.py             # Preparação dos dados, treinamento e avaliação
└── requirements.txt       # Dependências do projeto
```

---

## 🚀 Instalação e Execução

### Pré-requisitos

- Python instalado.
- `pip` para instalação das dependências.

### 1. Clonar o repositório

```bash
git clone https://github.com/SEU-USUARIO/spotify-emotion-classifier.git
cd spotify-emotion-classifier
```

### 2. Criar e ativar um ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

No Windows, a ativação pode ser feita com:

```powershell
.venv\Scripts\activate
```

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Executar a aplicação

Os artefatos necessários para a classificação já estão incluídos no repositório. Para iniciar a interface:

```bash
streamlit run app.py
```

### 5. Treinar os modelos novamente (opcional)

Para executar o processo de preparação, treinamento e avaliação:

```bash
python treinar.py
```

O script utiliza o KaggleHub para obter o dataset e atualiza os arquivos gerados nas pastas `artefatos/` e `graficos/`.

---

## 🔍 Avaliação dos Modelos

O treinamento compara três algoritmos:

- **K-Nearest Neighbors (K-NN):** testa diferentes valores de K e métricas de distância.
- **Decision Tree:** avalia diferentes limites de profundidade.
- **HistGradientBoosting:** utiliza um modelo de boosting baseado em árvores.

A avaliação considera Acurácia, Precisão, Recall, F1-Score e AUC-ROC. As matrizes de confusão são geradas para permitir a análise dos resultados por classe.
