import os
import pandas as pd
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)

# Download e carregamento dos dados
print("Baixando/localizando dataset no Kaggle...")
path = kagglehub.dataset_download("devdope/200k-spotify-songs-light-dataset")

# Monta o caminho do arquivo CSV
caminho_csv = os.path.join(path, "light_spotify_dataset.csv")
df = pd.read_csv(caminho_csv)

print(f"Dataset carregado com sucesso! Total inicial: {df.shape[0]} linhas e {df.shape[1]} colunas.")

# Limpeza dos dados
# Remove linhas duplicadas
antes_dup = len(df)
df = df.drop_duplicates()
print(f"Linhas duplicadas removidas: {antes_dup - len(df)}")

# Mantém apenas as emoções válidas
emocoes_validas = ['joy', 'sadness', 'anger', 'love', 'fear', 'surprise']
antes_filtro = len(df)
df = df[df['emotion'].isin(emocoes_validas)].copy()
print(f"Linhas com emoções inválidas removidas: {antes_filtro - len(df)}")

# Seleciona as características e a coluna alvo
colunas_features = [
    'Tempo', 'Loudness', 'Popularity', 'Energy', 'Danceability',
    'Positiveness', 'Speechiness', 'Liveness', 'Acousticness',
    'Instrumentalness', 'Explicit'
]
coluna_alvo = 'emotion'

df = df[colunas_features + [coluna_alvo]].dropna()
print(f"Total após limpeza e seleção de colunas: {df.shape[0]} linhas e {df.shape[1]} colunas.")

# Conversão das variáveis
# Converte Explicit para valores numéricos
df['Explicit'] = df['Explicit'].map({'Yes': 1, 'No': 0})

# Separa entradas e saída
X = df[colunas_features]
y_texto = df[coluna_alvo]

# Converte as emoções em números
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_texto)

print("\nMapeamento das classes (LabelEncoder):")
for indice, classe in enumerate(label_encoder.classes_):
    print(f"  {indice} ⇒ {classe}")

# Divisão treino/teste
# Separa 80% para treino e 20% para teste
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Usa uma amostra estratificada de 30.000 músicas
X_train, _, y_train, _ = train_test_split(
    X_train_full, y_train_full, train_size=30000, random_state=42, stratify=y_train_full
)

print(f"\nTamanho do conjunto de Treino (amostra estratificada): {X_train.shape[0]} músicas")
print(f"Tamanho do conjunto de Teste (20% originais): {X_test.shape[0]} músicas")

# Padronização dos dados
scaler = StandardScaler()

# Ajusta o scaler com os dados de treino
X_train_scaled = scaler.fit_transform(X_train)

# Aplica o mesmo scaler aos dados de teste
X_test_scaled = scaler.transform(X_test)

print("\nPadronização concluída! Dados prontos para a Etapa de Modelagem.")

# Treinamento e teste de hiperparâmetros
print("\n" + "=" * 60)
print("INICIANDO TREINAMENTO E TESTE DE HIPERPARÂMETROS")
print("=" * 60)

# Modelo 1: K-NN
print("\n[1/3] Testando K-NN (K = 3, 5, 7 | Euclidiana vs. Manhattan)...")

melhor_knn = None
melhor_f1_knn = -1
melhor_desc_knn = ""

for k in [3, 5, 7]:
    for metrica in ['euclidean', 'manhattan']:
        knn = KNeighborsClassifier(n_neighbors=k, metric=metrica, n_jobs=-1)
        knn.fit(X_train_scaled, y_train)
        
        y_pred = knn.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"  K={k} | Distância={metrica:<9} ⇒ Acurácia: {acc:.4f} | F1-Score: {f1:.4f}")
        
        if f1 > melhor_f1_knn:
            melhor_f1_knn = f1
            melhor_knn = knn
            melhor_desc_knn = f"K-NN (K={k}, {metrica})"

print(f"  >> Melhor K-NN selecionado: {melhor_desc_knn}")

# Modelo 2: Árvore de Decisão
print("\n[2/3] Testando Árvore de Decisão (impacto de max_depth no overfitting)...")

melhor_arvore = None
melhor_f1_arvore = -1
melhor_desc_arvore = ""

for profundidade in [5, 10, 15, None]:
    arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=42)
    arvore.fit(X_train_scaled, y_train)
    
    # Compara o desempenho no treino e no teste
    acc_treino = accuracy_score(y_train, arvore.predict(X_train_scaled))
    y_pred = arvore.predict(X_test_scaled)
    acc_teste = accuracy_score(y_test, y_pred)
    f1_teste = f1_score(y_test, y_pred, average='weighted')
    
    nome_prof = str(profundidade) if profundidade is not None else "None (Sem limite)"
    print(f"  max_depth={nome_prof:<17} ⇒ Treino: {acc_treino:.4f} | Teste: {acc_teste:.4f} | F1: {f1_teste:.4f}")
    
    if f1_teste > melhor_f1_arvore:
        melhor_f1_arvore = f1_teste
        melhor_arvore = arvore 
        melhor_desc_arvore = f"Árvore de Decisão (max_depth={profundidade})"

print(f"  >> Melhor Árvore selecionada: {melhor_desc_arvore}")

# Modelo 3: HistGradientBoosting
print("\n[3/3] Treinando Algoritmo Extra: HistGradientBoostingClassifier...")

modelo_boosting = HistGradientBoostingClassifier(
    max_iter=150,
    max_depth=10,
    learning_rate=0.1,
    random_state=42
)
modelo_boosting.fit(X_train_scaled, y_train)

y_pred_boost = modelo_boosting.predict(X_test_scaled)
acc_boost = accuracy_score(y_test, y_pred_boost)
f1_boost = f1_score(y_test, y_pred_boost, average='weighted')

print(f"  HistGradientBoosting ⇒ Acurácia: {acc_boost:.4f} | F1-Score: {f1_boost:.4f}")

# Avaliação dos modelos
print("\n" + "=" * 60)
print("AVALIAÇÃO FINAL DOS MODELOS NO CONJUNTO DE TESTE")
print("=" * 60)

# Cria as pastas de saída
os.makedirs("graficos", exist_ok=True)
os.makedirs("artefatos", exist_ok=True)

# Lista os modelos finais
modelos_finais = [
    ("K-NN (Melhor)", melhor_knn, "matriz_knn.png"),
    ("Árvore de Decisão (Melhor)", melhor_arvore, "matriz_arvore.png"),
    ("HistGradientBoosting (Extra)", modelo_boosting, "matriz_boosting.png"),
]

melhor_modelo_geral = None
melhor_f1_geral = -1
nome_campeao_geral = ""

for nome, modelo, arquivo_png in modelos_finais:
    # Obtém as previsões e probabilidades
    y_pred = modelo.predict(X_test_scaled)
    y_proba = modelo.predict_proba(X_test_scaled)

    # Calcula as métricas ponderadas
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')

    print(f"\nModelo: {nome}")
    print(f"  - Acurácia : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  - Precisão : {prec:.4f}")
    print(f"  - Recall   : {rec:.4f}")
    print(f"  - F1-Score : {f1:.4f}")
    print(f"  - AUC-ROC  : {auc:.4f}")

    # Gera a matriz de confusão
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title(f"Matriz de Confusão - {nome}")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join("graficos", arquivo_png), dpi=150)
    plt.close(fig)

    # Seleciona o melhor modelo pelo F1
    if f1 > melhor_f1_geral:
        melhor_f1_geral = f1
        melhor_modelo_geral = modelo
        nome_campeao_geral = nome

# Exportação dos artefatos
print("\n" + "=" * 60)
print(f"EXPORTANDO MODELO CAMPEÃO PARA A INTERFACE WEB: {nome_campeao_geral}")
print("=" * 60)

joblib.dump(melhor_modelo_geral, "artefatos/modelo_campeao.joblib")
joblib.dump(scaler, "artefatos/scaler.joblib")
joblib.dump(label_encoder, "artefatos/label_encoder.joblib")
joblib.dump(colunas_features, "artefatos/colunas.joblib")

print("Arquivos salvos na pasta 'artefatos/' com sucesso!")
print("Gráficos salvos na pasta 'graficos/' com sucesso!")
print("Agora você já pode executar a interface web com: streamlit run app.py")