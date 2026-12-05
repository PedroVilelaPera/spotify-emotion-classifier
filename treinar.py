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

# ==============================================================================
# 1. DOWNLOAD E CARREGAMENTO DA BASE DE DADOS (KAGGLE)
# ==============================================================================
print("Baixando/localizando dataset no Kaggle...")
path = kagglehub.dataset_download("devdope/200k-spotify-songs-light-dataset")

# Monta o caminho completo até o arquivo CSV dentro da pasta baixada
caminho_csv = os.path.join(path, "light_spotify_dataset.csv")
df = pd.read_csv(caminho_csv)

print(f"Dataset carregado com sucesso! Total inicial: {df.shape[0]} linhas e {df.shape[1]} colunas.")

# ==============================================================================
# 2. LIMPEZA DE DADOS (FASE 1 DO EDITAL)
# ==============================================================================
# 2.1 Remover linhas duplicadas exatas
antes_dup = len(df)
df = df.drop_duplicates()
print(f"Linhas duplicadas removidas: {antes_dup - len(df)}")

# 2.2 Filtrar apenas as 6 emoções válidas (removendo ruídos como 'True', 'pink', 'thirst')
emocoes_validas = ['joy', 'sadness', 'anger', 'love', 'fear', 'surprise']
antes_filtro = len(df)
df = df[df['emotion'].isin(emocoes_validas)].copy()
print(f"Linhas com emoções inválidas removidas: {antes_filtro - len(df)}")

# 2.3 Selecionar apenas as 11 colunas úteis (features) + a coluna alvo (emotion)
colunas_features = [
    'Tempo', 'Loudness', 'Popularity', 'Energy', 'Danceability',
    'Positiveness', 'Speechiness', 'Liveness', 'Acousticness',
    'Instrumentalness', 'Explicit'
]
coluna_alvo = 'emotion'

df = df[colunas_features + [coluna_alvo]].dropna()
print(f"Total após limpeza e seleção de colunas: {df.shape[0]} linhas e {df.shape[1]} colunas.")

# ==============================================================================
# 3. CONVERSÃO DE VARIÁVEIS CATEGÓRICAS (ENCODING)
# ==============================================================================
# 3.1 Converter 'Explicit' ('Yes'/'No') para números (1 e 0)
df['Explicit'] = df['Explicit'].map({'Yes': 1, 'No': 0})

# 3.2 Separar entradas (X) e saída/alvo (y)
X = df[colunas_features]
y_texto = df[coluna_alvo]

# 3.3 Converter as 6 emoções em texto para números inteiros (0 a 5)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_texto)

print("\nMapeamento das classes (LabelEncoder):")
for indice, classe in enumerate(label_encoder.classes_):
    print(f"  {indice} ⇒ {classe}")

# ==============================================================================
# 4. DIVISÃO TREINO / TESTE (80/20) E AMOSTRAGEM ESTRATIFICADA
# ==============================================================================
# Separa 80% para treino e 20% para teste mantendo a mesma proporção de emoções (stratify=y)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Reduz o conjunto de treino para 30.000 músicas mantendo a proporção das classes.
# Isso evita que o cálculo de distância do K-NN demore muitos minutos no PC.
X_train, _, y_train, _ = train_test_split(
    X_train_full, y_train_full, train_size=30000, random_state=42, stratify=y_train_full
)

print(f"\nTamanho do conjunto de Treino (amostra estratificada): {X_train.shape[0]} músicas")
print(f"Tamanho do conjunto de Teste (20% originais): {X_test.shape[0]} músicas")

# ==============================================================================
# 5. PADRONIZAÇÃO DOS DADOS (ESSENCIAL PARA O K-NN)
# ==============================================================================
scaler = StandardScaler()

# Calcula média e desvio padrão APENAS no treino e transforma o treino
X_train_scaled = scaler.fit_transform(X_train)

# Aplica a mesma régua (média/desvio do treino) nos dados de teste, sem vazar informação
X_test_scaled = scaler.transform(X_test)

print("\nPadronização concluída! Dados prontos para a Etapa de Modelagem.")

# ==============================================================================
# 6. MODELAGEM E TESTE DE HIPERPARÂMETROS (FASE 2 DO EDITAL + PONTO EXTRA)
# ==============================================================================
print("\n" + "=" * 60)
print("INICIANDO TREINAMENTO E TESTE DE HIPERPARÂMETROS")
print("=" * 60)

# ------------------------------------------------------------------------------
# 6.1 MODELO 1: K-NN (K-Nearest Neighbors)
# Requisito do edital: testar diferentes valores de K (3, 5, 7) e métricas
# de distância (Euclidiana vs. Manhattan).
# IMPORTANTE: usamos X_train_scaled e X_test_scaled (dados padronizados)!
# ------------------------------------------------------------------------------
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

# ------------------------------------------------------------------------------
# 6.2 MODELO 2: ÁRVORE DE DECISÃO (Decision Tree)
# Requisito do edital: avaliar o impacto de max_depth para evitar overfitting.
# IMPORTANTE: Árvores não precisam de padronização, mas funcionam igualmente bem
# com X_train ou X_train_scaled. Usaremos X_train_scaled para manter o fluxo único.
# ------------------------------------------------------------------------------
print("\n[2/3] Testando Árvore de Decisão (impacto de max_depth no overfitting)...")

melhor_arvore = None
melhor_f1_arvore = -1
melhor_desc_arvore = ""

for profundidade in [5, 10, 15, None]:
    arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=42)
    arvore.fit(X_train_scaled, y_train)
    
    # Avaliamos no TREINO e no TESTE para demonstrar o overfitting quando max_depth=None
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

# ------------------------------------------------------------------------------
# 6.3 MODELO 3 (EXTRA +1,0 PONTO): HistGradientBoostingClassifier
# Algoritmo não visto em sala: cria várias árvores em sequência, onde cada
# nova árvore tenta corrigir os erros cometidos pelas árvores anteriores.
# ------------------------------------------------------------------------------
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

# ==============================================================================
# 7. AVALIAÇÃO CIENTÍFICA E MÉTRICAS (FASE 3 DO EDITAL - PESO 40%)
# ==============================================================================
print("\n" + "=" * 60)
print("AVALIAÇÃO FINAL DOS MODELOS NO CONJUNTO DE TESTE")
print("=" * 60)

# Cria pastas para salvar os gráficos e os arquivos do modelo treinado
os.makedirs("graficos", exist_ok=True)
os.makedirs("artefatos", exist_ok=True)

# Dicionário reunindo os 3 modelos finais para avaliação padronizada
modelos_finais = [
    ("K-NN (Melhor)", melhor_knn, "matriz_knn.png"),
    ("Árvore de Decisão (Melhor)", melhor_arvore, "matriz_arvore.png"),
    ("HistGradientBoosting (Extra)", modelo_boosting, "matriz_boosting.png"),
]

melhor_modelo_geral = None
melhor_f1_geral = -1
nome_campeao_geral = ""

for nome, modelo, arquivo_png in modelos_finais:
    # 1. Previsão da classe (0 a 5) e das probabilidades de cada classe (usada no AUC)
    y_pred = modelo.predict(X_test_scaled)
    y_proba = modelo.predict_proba(X_test_scaled)

    # 2. Cálculo das 5 métricas obrigatórias (average='weighted' considera o desbalanceamento)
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

    # 3. Geração e salvamento da Matriz de Confusão em PNG
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)

    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title(f"Matriz de Confusão - {nome}")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(os.path.join("graficos", arquivo_png), dpi=150)
    plt.close(fig)

    # 4. Guarda o melhor modelo geral para ir para a página web
    if f1 > melhor_f1_geral:
        melhor_f1_geral = f1
        melhor_modelo_geral = modelo
        nome_campeao_geral = nome

# ==============================================================================
# 8. EXPORTAÇÃO DOS ARTEFATOS PARA A PÁGINA WEB (SEPARAÇÃO TREINO vs. DEPLOY)
# ==============================================================================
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