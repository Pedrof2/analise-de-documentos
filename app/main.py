# main.py (Atualizado com Data Augmentation e Dropout)

import os
import sys
import random # <-- 1. Importar 'random'

# Verificar dependências antes de importar
try:
    import numpy as np
    import pickle
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential
    # --- [MUDANÇA] Importar Dropout ---
    from tensorflow.keras.layers import Embedding, GlobalAveragePooling1D, Dense, Dropout
    # --- [FIM MUDANÇA] ---
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import EarlyStopping
    from sklearn.model_selection import train_test_split
    import matplotlib.pyplot as plt
except ImportError as e:
    print("="*60)
    print("❌ ERRO: Dependências não instaladas!")
    print("="*60)
    print(f"\nErro: {e}")
    print("\n📦 Para instalar as dependências, execute:")
    print("   pip install -r requirements.txt")
    print("\nOu instale manualmente:")
    print("   pip install tensorflow numpy scikit-learn matplotlib")
    print("="*60)
    sys.exit(1)


# --- [NOVO] 2. Mapa de Sinônimos para Data Augmentation ---
# Este é o "cérebro" do nosso aumento de dados.
# Chaves: palavras/frases a encontrar
# Valores: lista de sinônimos para substituir
SYNONYM_MAP = {
    # Confidencial (2)
    "segredo de justiça": ["sigilo processual", "reserva judicial", "processo sigiloso"],
    "confidencial": ["sigiloso", "restrito", "secreto", "privado"],
    "dados sensíveis": ["informações pessoais", "dados privados", "dados pessoais (LGPD)"],
    "sigilosa": ["restrita", "secreta"],
    "sensíveis": ["pessoais", "privados"],

    # Interno (1)
    "rascunho": ["minuta", "esboço", "versão preliminar"],
    "interno": ["para uso da equipe", "restrito ao time", "uso interno"],
    "revisar": ["verificar", "analisar", "checar"],
    "preliminar": ["inicial", "prévia"],

    # Público (0)
    "audiência": ["sessão", "audiência pública", "julgamento"],
    "publicado": ["divulgado", "anunciado", "tornado público"],
    "processo": ["autos", "o caso", "o feito"],
    "pública": ["aberta", "de acesso geral", "não restrita"],
    "marcada": ["agendada", "definida"],
}

def augment_text(sentence):
    """
    Aumenta uma sentença substituindo UMA palavra ou frase por um sinônimo.
    """
    # Pega as chaves (palavras originais) e embaralha para aleatoriedade
    original_phrases = list(SYNONYM_MAP.keys())
    random.shuffle(original_phrases)

    for phrase in original_phrases:
        # Verifica se a frase (em minúsculas) está na sentença (em minúsculas)
        if phrase in sentence.lower():
            # Encontrou uma palavra/frase para substituir
            replacement = random.choice(SYNONYM_MAP[phrase])

            # Tenta substituir mantendo o case (de forma simples)
            # Procura pela versão capitalizada
            if sentence.find(phrase.capitalize()) != -1:
                sentence = sentence.replace(phrase.capitalize(), replacement.capitalize(), 1)
            # Procura pela versão em minúsculas
            else:
                sentence = sentence.replace(phrase, replacement, 1)

            # Retorna após a *primeira* substituição para não desfigurar a frase
            return sentence

    # Se não encontrou nada para substituir, retorna a original
    return sentence
# --- [FIM NOVO] ---


# --- 1. Dados de Treinamento (Carregados de Ficheiros) ---
print("--- Iniciando Treinamento do Modelo (Lendo Ficheiros) ---")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_DATA_DIR = os.path.join(BASE_DIR, 'training_data')

texts = []
labels = []

files_to_load = {
    'doc_publico.txt': 0,
    'doc_interno.txt': 1,
    'doc_confidencial.txt': 2
}

print("Carregando dados dos ficheiros .txt...")
for filename, label in files_to_load.items():
    file_path = os.path.join(TRAINING_DATA_DIR, filename)

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip() 
                if line: 
                    texts.append(line)
                    labels.append(label)
        print(f"  -> Carregado com sucesso: {filename} (Rótulo: {label})")
    except FileNotFoundError:
        print(f"[ERRO] Ficheiro não encontrado: {file_path}.")
        print(f"       Certifique-se que a pasta 'training_data' existe no mesmo nível do 'main.py'.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERRO] Não foi possível ler {file_path}: {e}")
        sys.exit(1)

if not texts:
    print("[ERRO FATAL] Nenhum dado de treino foi carregado. Terminando.")
    exit()

print(f"\nTotal de {len(texts)} exemplos de treino (originais) carregados.")

# --- [NOVO] 3. Lógica de Data Augmentation ---
AUGMENTATION_FACTOR = 10 # Quantas novas versões de CADA frase vamos criar
augmented_texts = []
augmented_labels = []

print(f"Iniciando Data Augmentation (Fator: {AUGMENTATION_FACTOR}x)...")

for text, label in zip(texts, labels):
    # 1. Adiciona a frase original
    augmented_texts.append(text)
    augmented_labels.append(label)
    
    # 2. Cria N novas versões
    for _ in range(AUGMENTATION_FACTOR):
        new_text = augment_text(text)
        augmented_texts.append(new_text)
        augmented_labels.append(label)

# Substitui as listas originais pelas listas aumentadas
texts = augmented_texts
labels = augmented_labels

print(f"Data Augmentation concluído. Novo total de exemplos: {len(texts)}")
# --- [FIM NOVO] ---


# --- 4. Pré-processamento de Texto ---
tokenizer = Tokenizer(num_words=1000, oov_token="<UNK>")
tokenizer.fit_on_texts(texts)

MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)
TOKENIZER_PATH = os.path.join(MODELS_DIR, 'tokenizer.pkl')

with open(TOKENIZER_PATH, 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Tokenizer salvo em {TOKENIZER_PATH}")

sequences = tokenizer.texts_to_sequences(texts)
MAX_SEQUENCE_LEN = 20
X = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LEN)
y = to_categorical(labels, num_classes=3)

# Divisão de Treino e Validação
X_treino, X_val, y_treino, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Dados divididos: {len(X_treino)} para treino, {len(X_val)} para validação.")


# --- 5. Arquitetura da Rede Neural (Classificação) ---
print("Construindo arquitetura do modelo...")
model = Sequential()
model.add(Embedding(input_dim=len(tokenizer.word_index) + 1,
                    output_dim=16,
                    input_length=MAX_SEQUENCE_LEN))
model.add(GlobalAveragePooling1D())
# --- [NOVO] 4. Camada de Dropout ---
# "Desliga" 50% dos neurônios aleatoriamente durante o treino
# para forçar o modelo a não "decorar" o caminho.
model.add(Dropout(0.5)) 
# --- [FIM NOVO] ---
model.add(Dense(units=8, activation='relu'))
model.add(Dense(units=3, activation='softmax'))

# --- 6. Compilação e Treinamento ---
model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

parada_antecipada = EarlyStopping(
    monitor='val_loss',
    patience=5,
    verbose=1,
    restore_best_weights=True
)

print("Treinando o modelo...")

# --- [MUDANÇA] Aumentei o batch_size ---
# Como temos mais dados, podemos treinar em lotes maiores (mais rápido)
resultado = model.fit(X_treino, y_treino,
                      epochs=50, 
                      batch_size=16, # <-- MUDANÇA (era 2)
                      validation_data=(X_val, y_val),
                      callbacks=[parada_antecipada],
                      verbose=2)

print("Treinamento concluído.")

# --- 7. CÓDIGO DO GRÁFICO DE OVERFITTING ---
print("Gerando gráficos de overfitting...")

# Gráfico de Acurácia
plt.plot(resultado.history['accuracy'])
plt.plot(resultado.history['val_accuracy'])
plt.title('Acurácia do Modelo (Pós-Augmentation e Dropout)')
plt.ylabel('Acurácia')
plt.xlabel('Época')
plt.legend(['Treino', 'Validação'], loc='upper left')
plt.grid(True)
plt.savefig(os.path.join(MODELS_DIR, 'grafico_acuracia_v2.png'))
plt.clf() 

# Gráfico de Perda (Loss)
plt.plot(resultado.history['loss'])
plt.plot(resultado.history['val_loss'])
plt.title('Perda (Loss) do Modelo (Pós-Augmentation e Dropout)')
plt.ylabel('Perda (Loss)')
plt.xlabel('Época')
plt.legend(['Treino', 'Validação'], loc='upper left')
plt.grid(True)
plt.savefig(os.path.join(MODELS_DIR, 'grafico_perda_v2.png'))
plt.clf() 

print(f"Gráficos 'grafico_acuracia_v2.png' e 'grafico_perda_v2.png' salvos em {MODELS_DIR}")


# --- 8. Salvar o Modelo ---
MODEL_PATH = os.path.join(MODELS_DIR, 'text_classifier_model.keras')
model.save(MODEL_PATH)
print(f"Modelo (com os melhores pesos) salvo em '{MODEL_PATH}'")
print("--- Treinamento Finalizado ---")