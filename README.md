<h1 align="center">🤖 IOT-GESTO-SALA</h1>

<p align="center">
  <strong>Reconhecimento de gestos e postura corporal em tempo real — da webcam ao ESP32-CAM.</strong><br>
  Um pipeline modular de <em>Computer Vision</em> + <em>Machine Learning</em> que detecta poses
  (sentado, em pé, acenando…) e conversa com hardware IoT pela rede.
</p>

<p align="center">
  <img alt="Python"        src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="MediaPipe"     src="https://img.shields.io/badge/MediaPipe-Pose-00A98F?logo=google&logoColor=white">
  <img alt="scikit-learn"  src="https://img.shields.io/badge/scikit--learn-LogReg-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="OpenCV"        src="https://img.shields.io/badge/OpenCV-Realtime-5C3EE8?logo=opencv&logoColor=white">
  <img alt="ESP32-CAM"     src="https://img.shields.io/badge/ESP32--CAM-WiFi-E7352C?logo=espressif&logoColor=white">
  <img alt="Plataforma"    src="https://img.shields.io/badge/Windows-.bat%20ready-0078D6?logo=windows&logoColor=white">
</p>

---

## 📌 O que é isso?

O **IOT-GESTO-SALA** é um sistema que **enxerga uma pessoa, entende o que ela está fazendo
com o corpo e reage a isso**. Ele tem duas faces que compartilham o mesmo cérebro de ML:

1. **🎥 Modo Webcam (genérico):** colete dados de *qualquer* movimento, treine um modelo e
   compare tudo ao vivo na tela. Serve para pular, agachar, levantar o braço, postura — o que você quiser.
2. **🌐 Modo IoT (ESP32-CAM):** uma **ponte** (`bridge.py`) puxa fotos de um ESP32-CAM pela WiFi,
   classifica a pose no PC e devolve o resultado para o ESP, que exibe num *chat* web. É a base
   para automação por gesto numa sala (ligar/desligar dispositivos, registrar presença, etc.).

Por baixo dos panos é sempre o mesmo truque: **MediaPipe Pose** transforma o corpo em **33 pontos
(landmarks)** e um modelo **scikit-learn** aprende a separar uma pose da outra.

---

## 🧠 Como funciona (arquitetura)

```mermaid
flowchart LR
    subgraph CAPTURA["📷 Captura"]
        WC[Webcam local]
        ESP[ESP32-CAM<br/>http://192.168.4.1]
    end

    subgraph CEREBRO["🧠 Cérebro (PC / Python)"]
        MP[MediaPipe Pose<br/>33 landmarks x,y,z,visibility]
        ML[Modelo scikit-learn<br/>StandardScaler + LogisticRegression]
    end

    subgraph SAIDA["📤 Saída"]
        TELA[Painel ao vivo<br/>testar.py]
        CHAT[Chat do ESP32<br/>POST /api/postura]
    end

    WC  --> MP
    ESP -- "GET /api/snapshot" --> MP
    MP --> ML
    ML --> TELA
    ML --> CHAT
    CHAT -.-> ESP
```

| Etapa | O que acontece |
|------|----------------|
| **1. Capturar** | Frame vem da webcam (`coletar`/`testar`) ou de um snapshot JPEG do ESP32-CAM (`bridge`). |
| **2. Extrair**  | MediaPipe Pose devolve **33 landmarks**, cada um com `x, y, z, visibility` → **132 features** por frame. |
| **3. Classificar** | O `Pipeline` (`StandardScaler` → `LogisticRegression`) prevê a classe e a **confiança** (`predict_proba`). |
| **4. Reagir** | Mostra na tela e/ou envia para o ESP32 (só acima do limiar de confiança, com *cooldown* anti-spam). |

---

## ✋ Classes reconhecidas (modelo incluso)

O modelo `modelos/postura.pkl` já vem treinado com estes gestos:

| Tecla na coleta | Classe     | Descrição                        | Amostras no dataset |
|:---------------:|------------|----------------------------------|:-------------------:|
| `1`             | `sentado`  | Pessoa sentada                   | 65 |
| `2`             | `em_pe`    | Em pé, braços abaixados          | 23 |
| `3`             | `acenando` | Em pé, um braço levantado/acenando | 44 |

> 💡 Você **não está preso** a essas classes. O pipeline é genérico — crie quantos movimentos quiser (veja abaixo).

---

## 📂 Estrutura do projeto

```
modular/
├── config.py                 # ⚙️ Configurações centrais (câmera, thresholds, paths)
├── coletar.py                # 🎬 Coleta landmarks de qualquer movimento via webcam → CSV
├── treinar.py                # 🏋️ Treina o modelo a partir do CSV → .pkl
├── testar.py                 # 🧪 Compara TODOS os modelos ao vivo, com painel de confiança
├── bridge.py                 # 🌉 Ponte ESP32-CAM ⇄ classificador (modo IoT)
│
├── dados/
│   └── postura.csv           # 📊 Dataset coletado (132 features + classe)
├── modelos/
│   └── postura.pkl           # 🧠 Modelo treinado {"modelo": pipeline, "classes": [...]}
│
├── esp32cam_postura/
│   └── esp32cam_postura.ino  # 🔌 Sketch Arduino do módulo atuador (motor via PWM)
│
└── *.bat                     # 🪟 Atalhos de 1 clique para Windows
    ├── GRAVAR.bat            #    → coleta de dados
    ├── TREINAR.bat           #    → treino
    ├── TESTAR.bat            #    → teste ao vivo (webcam)
    └── INICIAR_BRIDGE.bat    #    → inicia a ponte ESP32-CAM
```

---

## 🚀 Instalação

Requer **Python 3.10+** (o código usa anotações como `str | None`).

```bash
git clone https://github.com/ArthurMatias/IOT-GESTO-SALA.git
cd IOT-GESTO-SALA

# (recomendado) ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
# source .venv/bin/activate

pip install opencv-python mediapipe scikit-learn pandas numpy requests
```

> `requests` só é necessário para o **modo IoT** (`bridge.py`). O resto roda só com webcam.

---

## 🎥 Modo Webcam — colete, treine e teste qualquer movimento

### 1️⃣ Coletar dados

```bash
python coletar.py <nome_movimento> <classe1> <classe2> [classe3 ...]
```

Exemplos:

```bash
python coletar.py postura sentado em_pe acenando
python coletar.py pular   chao   no_ar
python coletar.py bracos  baixo  meio   cima
```

Com a janela da câmera aberta, faça a pose e aperte a tecla da classe:

| Tecla | Ação                                   |
|:-----:|----------------------------------------|
| `1`…`9` | Salva o frame atual como aquela classe |
| `q`   | Encerra e grava `dados/<nome>.csv`     |

> 🎯 Capture **pelo menos ~20–40 amostras por classe**, variando ângulo e distância. Mais dados = mais acurácia.

### 2️⃣ Treinar

```bash
python treinar.py postura     # um movimento específico
python treinar.py --todos     # treina todos os CSVs de dados/ de uma vez
```

O modelo vai para `modelos/<nome>.pkl` e a **acurácia + relatório de classificação** aparecem no terminal.

### 3️⃣ Testar ao vivo

```bash
python testar.py
```

Abre a webcam com um **painel lateral** mostrando, para cada modelo carregado, a classe prevista e
a barra de confiança. O melhor palpite fica **destacado em verde** (apenas se a confiança ≥ 60%).
Aperte `q` para sair.

---

## 🌐 Modo IoT — ESP32-CAM + Bridge

Neste modo, a câmera é um **ESP32-CAM** rodando em modo *Access Point* (`http://192.168.4.1`) que:

- serve um snapshot JPEG em **`GET /api/snapshot`**;
- aceita o resultado da classificação em **`POST /api/postura`** e o exibe num chat web.

A ponte faz o ciclo a cada poucos segundos:

```
ESP32-CAM ──GET /api/snapshot──► bridge.py ──MediaPipe+modelo──► classe + confiança
     ▲                                                                   │
     └────────────────── POST /api/postura ◄────────────────────────────┘
```

Rodando:

```bash
# 1. conecte o PC à rede WiFi do ESP32-CAM
# 2. inicie a ponte
python bridge.py

# opções úteis:
python bridge.py --url http://192.168.4.1 --interval 2.5 --no-preview
```

| Flag          | Padrão                      | Descrição |
|---------------|-----------------------------|-----------|
| `--url`       | `http://192.168.4.1`        | Endereço do ESP32-CAM |
| `--model`     | `modelos/postura.pkl`       | Caminho do `.pkl` treinado |
| `--interval`  | `2.5`                       | Segundos entre classificações (maior = menos carga no ESP) |
| `--no-preview`| *(desligado)*               | Roda sem a janela de preview do OpenCV |

A ponte só envia ao ESP quando **confiança ≥ 70%** e respeita um **cooldown de 5s** para não repetir
a mesma classe — evita floodar o chat. Pressione `q` na janela (ou `Ctrl+C`) para encerrar.

> 🔌 O sketch em `esp32cam_postura/esp32cam_postura.ino` é o **módulo atuador** (controle de um motor
> via PWM, com botões de liga/desliga) — a base para acionar um dispositivo físico a partir do gesto
> reconhecido. O firmware do servidor de imagem/chat do ESP32-CAM (que expõe `/api/snapshot` e
> `/api/postura`) deve ser gravado separadamente na placa.

---

## 🪟 Atalhos para Windows (1 clique)

Quem está no Windows não precisa de terminal — é só dar **duplo clique**:

| Arquivo              | Faz                                              |
|----------------------|--------------------------------------------------|
| `GRAVAR.bat`         | Coleta de dados de postura (`sentado/em_pe/acenando`) |
| `TREINAR.bat`        | Treina o modelo de postura                       |
| `TESTAR.bat`         | Teste ao vivo na webcam                          |
| `INICIAR_BRIDGE.bat` | Inicia a ponte com o ESP32-CAM                   |

> ⚠️ Os `.bat` usam o caminho `C:\Users\User\Downloads\arthur\modular`. Ajuste a linha `cd /d ...`
> no topo de cada arquivo se o projeto estiver em outra pasta.

---

## ⚙️ Configurações

Edite [`config.py`](config.py) para mudar o comportamento global:

| Variável                     | Padrão | Descrição |
|------------------------------|:------:|-----------|
| `CAMERA_ID`                  | `0`    | Índice da webcam (0 = padrão) |
| `MIN_CONFIDENCE`             | `0.6`  | Confiança mínima para declarar um *match* no `testar.py` |
| `POSE_COMPLEXITY`            | `0`    | Complexidade do MediaPipe (`0`=rápido … `2`=preciso) |
| `POSE_DETECTION_CONFIDENCE`  | `0.5`  | Limiar de detecção de pose |
| `POSE_TRACKING_CONFIDENCE`   | `0.5`  | Limiar de rastreamento de pose |
| `NUM_LANDMARKS`              | `33`   | Landmarks do MediaPipe Pose |
| `FEATURES_PER_LANDMARK`      | `4`    | `x, y, z, visibility` → **132 features** no total |

---

## 🔬 Sob o capô (o modelo)

- **Features:** 33 landmarks × `(x, y, z, visibility)` = **132 valores** por frame.
- **Pipeline:** `StandardScaler` → `LogisticRegression(max_iter=1000)`.
- **Split:** 70% treino / 30% teste, com *stratify* por classe (cai para split simples se houver poucas amostras).
- **Persistência:** o `.pkl` guarda `{"modelo": pipeline, "classes": [...]}`. O `bridge.py` também aceita
  modelos "crus" (sem o dicionário), por compatibilidade com outros projetos.

É um modelo leve **de propósito**: roda em tempo real numa máquina comum e é fácil de re-treinar com
poucos exemplos.

---

## 🧯 Solução de problemas

| Sintoma | Causa provável / solução |
|---------|--------------------------|
| `Erro: não foi possível abrir a câmera` | Outra app usando a webcam, ou índice errado → ajuste `CAMERA_ID` em `config.py`. |
| `Snapshot falhou` no bridge | PC não está na rede do ESP32-CAM, IP errado, ou ESP sobrecarregado → confira `--url` e aumente `--interval`. |
| `Modelo não encontrado` | Rode o treino primeiro (`treinar.py` / `TREINAR.bat`) para gerar o `.pkl`. |
| "Pose não detectada" o tempo todo | Melhore a iluminação, apareça de corpo (mais) inteiro, ou suba `POSE_COMPLEXITY` para `1`. |
| Acurácia baixa | Colete mais amostras por classe e varie ângulos/distâncias. |

---

## 🗺️ Ideias para evoluir

- [ ] Acionar o motor/atuador automaticamente a partir do gesto (ex.: `acenando` → liga).
- [ ] Servidor de imagem nativo no ESP32-CAM versionado neste repo.
- [ ] Suavização temporal (votação sobre N frames) para reduzir oscilação.
- [ ] Trocar `LogisticRegression` por modelos mais robustos (SVM, RandomForest) quando houver mais dados.
- [ ] Reconhecimento de **sequências** de gestos (não só pose estática).

---

## 📜 Licença & créditos

Projeto educacional de **IoT + Visão Computacional**. Sinta-se livre para usar, estudar e adaptar.

Construído com [MediaPipe](https://google.github.io/mediapipe/) · [OpenCV](https://opencv.org/) ·
[scikit-learn](https://scikit-learn.org/) · [ESP32-CAM](https://docs.espressif.com/).

<p align="center"><sub>Feito com ☕ por <a href="https://github.com/ArthurMatias">Arthur Matias</a></sub></p>
