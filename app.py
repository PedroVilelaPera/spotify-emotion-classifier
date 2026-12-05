import joblib
import pandas as pd
import streamlit as st

# Configuração da página
st.set_page_config(
    page_title="Classificador de Emoções - Spotify",
    page_icon="🎵",
    layout="centered"
)

st.title("🎵 Classificador de Emoções de Músicas do Spotify")
st.write(
    "Insira as características musicais abaixo para prever em tempo real "
    "qual emoção a música transmite."
)

# Carrega os artefatos treinados
@st.cache_resource
def carregar_artefatos():
    modelo = joblib.load("artefatos/modelo_campeao.joblib")
    scaler = joblib.load("artefatos/scaler.joblib")
    label_encoder = joblib.load("artefatos/label_encoder.joblib")
    colunas = joblib.load("artefatos/colunas.joblib")
    return modelo, scaler, label_encoder, colunas

modelo, scaler, label_encoder, colunas_features = carregar_artefatos()

# Interface de entrada
st.subheader("🎛️ Características da Música")

modo = st.radio(
    "Modo de personalização:",
    options=["Simples", "Avançado"],
    horizontal=True,
    help="No modo Simples, apenas os atributos principais são exibidos; os demais assumem valores padrão."
)

# Valores padrão das características
VALORES_PADRAO = {
    'Tempo': 120,
    'Loudness': -7.2,
    'Popularity': 39,
    'Energy': 64,
    'Danceability': 60,
    'Positiveness': 47,
    'Speechiness': 6,
    'Liveness': 13,
    'Acousticness': 14,
    'Instrumentalness': 0,
    'Explicit': "Não"
}

if modo == "Simples":
    st.caption("Ajuste os 4 atributos principais de humor e ritmo. Os demais parâmetros usarão valores padrão neutros.")
    col1, col2 = st.columns(2)
    
    with col1:
        energy = st.slider("Energy (Energia)", min_value=0, max_value=100, value=VALORES_PADRAO['Energy'])
        positiveness = st.slider("Positiveness (Positividade / Valência)", min_value=0, max_value=100, value=VALORES_PADRAO['Positiveness'])
    
    with col2:
        danceability = st.slider("Danceability (Dançabilidade)", min_value=0, max_value=100, value=VALORES_PADRAO['Danceability'])
        acousticness = st.slider("Acousticness (Acústica)", min_value=0, max_value=100, value=VALORES_PADRAO['Acousticness'])

    # Usa valores padrão para as características ocultas
    tempo = VALORES_PADRAO['Tempo']
    loudness = VALORES_PADRAO['Loudness']
    popularity = VALORES_PADRAO['Popularity']
    speechiness = VALORES_PADRAO['Speechiness']
    liveness = VALORES_PADRAO['Liveness']
    instrumentalness = VALORES_PADRAO['Instrumentalness']
    explicit_texto = VALORES_PADRAO['Explicit']

else:
    st.caption("Controle completo sobre todas as 11 variáveis extraídas pelo Spotify.")
    col1, col2 = st.columns(2)

    with col1:
        tempo = st.slider("Tempo (BPM)", min_value=30, max_value=210, value=VALORES_PADRAO['Tempo'])
        loudness = st.slider("Loudness / Volume (dB)", min_value=-50.0, max_value=5.0, value=VALORES_PADRAO['Loudness'], step=0.1)
        energy = st.slider("Energy (Energia)", min_value=0, max_value=100, value=VALORES_PADRAO['Energy'])
        danceability = st.slider("Danceability (Dançabilidade)", min_value=0, max_value=100, value=VALORES_PADRAO['Danceability'])
        positiveness = st.slider("Positiveness (Positividade / Valência)", min_value=0, max_value=100, value=VALORES_PADRAO['Positiveness'])
        popularity = st.slider("Popularity (Popularidade)", min_value=0, max_value=100, value=VALORES_PADRAO['Popularity'])

    with col2:
        speechiness = st.slider("Speechiness (Presença de fala)", min_value=0, max_value=100, value=VALORES_PADRAO['Speechiness'])
        liveness = st.slider("Liveness (Ao vivo / Plateia)", min_value=0, max_value=100, value=VALORES_PADRAO['Liveness'])
        acousticness = st.slider("Acousticness (Acústica)", min_value=0, max_value=100, value=VALORES_PADRAO['Acousticness'])
        instrumentalness = st.slider("Instrumentalness (Instrumental)", min_value=0, max_value=100, value=VALORES_PADRAO['Instrumentalness'])
        explicit_texto = st.selectbox("Explicit (Conteúdo explícito?)", options=["Não", "Sim"])

# Converte a seleção para formato numérico
explicit = 1 if explicit_texto == "Sim" else 0

# Executa a classificação
st.markdown("---")
botao_prever = st.button("🔮 Classificar Emoção da Música", type="primary", use_container_width=True)

# Predição e resultado
if botao_prever:
    # Monta os dados de entrada
    dados_entrada = {
        'Tempo': tempo,
        'Loudness': loudness,
        'Popularity': popularity,
        'Energy': energy,
        'Danceability': danceability,
        'Positiveness': positiveness,
        'Speechiness': speechiness,
        'Liveness': liveness,
        'Acousticness': acousticness,
        'Instrumentalness': instrumentalness,
        'Explicit': explicit
    }

    # Mantém a mesma ordem de colunas usada no treinamento
    df_entrada = pd.DataFrame([dados_entrada])[colunas_features]

    # Padroniza os dados com o scaler treinado
    entrada_padronizada = scaler.transform(df_entrada)

    # Obtém a classe e as probabilidades
    classe_prevista_num = modelo.predict(entrada_padronizada)[0]
    probabilidades = modelo.predict_proba(entrada_padronizada)[0]

    # Converte o índice previsto para o nome da emoção
    emocao_prevista = label_encoder.inverse_transform([classe_prevista_num])[0]
    confianca = probabilidades[classe_prevista_num] * 100

    # Tradução visual das emoções
    mapa_visual = {
        'joy': ('😄 Alegria (Joy)', '#2ecc71'),
        'sadness': ('😢 Tristeza (Sadness)', '#3498db'),
        'anger': ('😡 Raiva (Anger)', '#e74c3c'),
        'love': ('❤️ Amor / Romance (Love)', '#e91e63'),
        'fear': ('😨 Medo / Tensão (Fear)', '#9b59b6'),
        'surprise': ('😲 Surpresa (Surprise)', '#f1c40f'),
    }
    rotulo_bonito, _ = mapa_visual.get(emocao_prevista, (emocao_prevista, '#333'))

    # Exibe o resultado principal
    st.subheader("🎯 Resultado da Classificação")
    st.success(f"**Emoção Predita:** {rotulo_bonito}  \n**Confiança do modelo:** {confianca:.1f}%")

    # Exibe as probabilidades por emoção
    st.write("📊 **Distribuição de Probabilidades por Emoção (%):**")
    df_probs = pd.DataFrame({
        'Emoção': label_encoder.classes_,
        'Probabilidade (%)': probabilidades * 100
    }).set_index('Emoção')

    st.bar_chart(df_probs)