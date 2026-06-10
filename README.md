# Reconhecimento de Movimentos — Versão Modular

Pipeline genérico para coletar, treinar e testar qualquer tipo de movimento corporal usando MediaPipe + Scikit-learn.

---

## Dependências

As mesmas do projeto principal. Se ainda não instalou:

```bash
pip install opencv-python mediapipe scikit-learn pandas numpy
```

---

## Estrutura

```
modular/
├── config.py      # Configurações centrais (câmera, thresholds, paths)
├── coletar.py     # Coleta dados de qualquer movimento via webcam
├── treinar.py     # Treina modelo a partir dos dados coletados
├── testar.py      # Compara todos os modelos em tempo real
├── dados/         # CSVs gerados pelo coletar.py
└── modelos/       # Modelos .pkl gerados pelo treinar.py
```

---

## Passo a passo

### 1. Coletar dados

Execute `coletar.py` passando o nome do movimento e os nomes das classes:

```bash
python3 coletar.py <nome_movimento> <classe1> <classe2> [classe3 ...]
```

**Exemplos:**

```bash
python3 coletar.py pular chao no_ar
python3 coletar.py sentar em_pe sentado
python3 coletar.py bracos baixo meio cima
python3 coletar.py parado parado
```

**Controles na janela da câmera:**

| Tecla | Ação |
|-------|------|
| `1`   | Salva o frame atual como `classe1` |
| `2`   | Salva o frame atual como `classe2` |
| `3`   | Salva o frame atual como `classe3` |
| `q`   | Encerra e grava o CSV em `dados/` |

O arquivo é salvo em `dados/<nome_movimento>.csv`.  
Quanto mais amostras por classe, melhor a acurácia. Recomendado: **ao menos 20 por classe**.

---

### 2. Treinar o modelo

Após coletar os dados, treine o modelo:

```bash
# Treinar um movimento específico
python3 treinar.py <nome_movimento>

# Treinar todos os CSVs de uma vez
python3 treinar.py --todos
```

**Exemplos:**

```bash
python3 treinar.py pular
python3 treinar.py --todos
```

O modelo é salvo em `modelos/<nome_movimento>.pkl`.  
A acurácia e o relatório de classificação são exibidos no terminal.

---

### 3. Testar em tempo real

Com ao menos um modelo treinado, execute:

```bash
python3 testar.py
```

A janela exibe:
- O feed da câmera com os pontos de pose detectados
- Um painel lateral com **todos os movimentos carregados**
- A confiança de cada modelo para o frame atual
- O melhor match destacado em verde (somente se confiança ≥ 60%)

Pressione `q` para sair.

---

## Configurações

Edite [config.py](config.py) para ajustar o comportamento:

| Variável | Padrão | Descrição |
|----------|--------|-----------|
| `CAMERA_ID` | `0` | Índice da câmera (0 = padrão) |
| `MIN_CONFIDENCE` | `0.6` | Confiança mínima para declarar um match |
| `POSE_COMPLEXITY` | `0` | Complexidade do MediaPipe (0=rápido, 2=preciso) |
| `POSE_DETECTION_CONFIDENCE` | `0.5` | Limiar de detecção de pose |
| `POSE_TRACKING_CONFIDENCE` | `0.5` | Limiar de rastreamento de pose |

---

## Exemplo completo

```bash
# 1. Coletar dados para dois movimentos
python3 coletar.py pular chao no_ar
python3 coletar.py agachar em_pe agachado

# 2. Treinar todos
python3 treinar.py --todos

# 3. Testar
python3 testar.py
```
