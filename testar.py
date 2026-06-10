"""
Testa em tempo real todos os modelos treinados e compara qual movimento
se adequa melhor ao que a câmera está vendo.

Uso:
    python testar.py

Mostra no vídeo:
    - A confiança de cada movimento carregado
    - O movimento com maior confiança destacado
"""
import sys
import os
import pickle
import glob

import cv2
import numpy as np
import mediapipe as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODEL_DIR, CAMERA_ID, MIN_CONFIDENCE, POSE_COMPLEXITY, POSE_DETECTION_CONFIDENCE, POSE_TRACKING_CONFIDENCE


def carregar_modelos() -> dict:
    modelos = {}
    for pkl_path in sorted(glob.glob(os.path.join(MODEL_DIR, "*.pkl"))):
        nome = os.path.splitext(os.path.basename(pkl_path))[0]
        with open(pkl_path, "rb") as f:
            dados = pickle.load(f)
        modelos[nome] = dados
        print(f"  Carregado: {nome} | classes: {dados['classes']}")
    return modelos


def extrair_features(results) -> np.ndarray | None:
    if not results.pose_landmarks:
        return None
    row = []
    for lm in results.pose_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(row).reshape(1, -1)


def prever_todos(modelos: dict, features: np.ndarray) -> dict:
    """Retorna {nome_movimento: (classe_predita, confianca_max)}."""
    resultados = {}
    for nome, dados in modelos.items():
        modelo = dados["modelo"]
        proba = modelo.predict_proba(features)[0]
        idx = int(np.argmax(proba))
        classe = modelo.classes_[idx]
        confianca = float(proba[idx])
        resultados[nome] = (classe, confianca)
    return resultados


def desenhar_painel(frame, resultados: dict, melhor: str | None):
    h, w = frame.shape[:2]
    painel_w = 320
    painel = np.zeros((h, painel_w, 3), dtype=np.uint8)
    painel[:] = (25, 25, 25)

    cv2.putText(painel, "MOVIMENTOS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
    cv2.line(painel, (10, 40), (painel_w - 10, 40), (80, 80, 80), 1)

    y = 70
    for nome, (classe, conf) in sorted(resultados.items(), key=lambda x: -x[1][1]):
        eh_melhor = nome == melhor
        cor_nome = (0, 230, 100) if eh_melhor else (160, 160, 160)
        cor_barra = (0, 200, 80) if eh_melhor else (80, 120, 200)

        prefixo = ">> " if eh_melhor else "   "
        cv2.putText(painel, f"{prefixo}{nome}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, cor_nome, 2 if eh_melhor else 1)
        y += 20

        cv2.putText(painel, f"   {classe}  {conf:.0%}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
        y += 18

        barra_max = painel_w - 30
        barra_w = int(barra_max * conf)
        cv2.rectangle(painel, (15, y), (15 + barra_max, y + 10), (50, 50, 50), -1)
        cv2.rectangle(painel, (15, y), (15 + barra_w, y + 10), cor_barra, -1)
        y += 24

        if eh_melhor and conf >= MIN_CONFIDENCE:
            cv2.putText(painel, "   * MELHOR MATCH *", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 200), 1)
            y += 20

        y += 8

    return np.hstack([frame, painel])


def testar():
    print("Carregando modelos...")
    modelos = carregar_modelos()
    if not modelos:
        print(f"Nenhum modelo encontrado em {MODEL_DIR}/")
        print("Execute treinar.py primeiro.")
        sys.exit(1)

    print(f"\n{len(modelos)} modelo(s) carregado(s). Iniciando câmera...")

    pose = mp.solutions.pose.Pose(
        model_complexity=POSE_COMPLEXITY,
        min_detection_confidence=POSE_DETECTION_CONFIDENCE,
        min_tracking_confidence=POSE_TRACKING_CONFIDENCE,
    )
    draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Erro: não foi possível abrir a câmera.")
        sys.exit(1)

    print("Pressione [q] para sair.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        melhor = None
        resultados = {}

        if results.pose_landmarks:
            draw.draw_landmarks(frame, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
            features = extrair_features(results)
            if features is not None:
                resultados = prever_todos(modelos, features)
                if resultados:
                    melhor = max(resultados, key=lambda n: resultados[n][1])
                    _, conf_melhor = resultados[melhor]
                    if conf_melhor < MIN_CONFIDENCE:
                        melhor = None
        else:
            cv2.putText(frame, "Pose nao detectada", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if resultados:
            saida = desenhar_painel(frame, resultados, melhor)
        else:
            saida = frame

        cv2.imshow("Testar Movimentos", saida)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()


if __name__ == "__main__":
    testar()
