"""
╔══════════════════════════════════════════════════════════════════╗
║  bridge.py — Ponte ESP32-CAM <-> classificador de postura no PC  ║
╠══════════════════════════════════════════════════════════════════╣
║  Fluxo:                                                          ║
║    1. busca um snapshot JPEG do ESP32 (GET /api/snapshot)        ║
║    2. roda MediaPipe Pose → 33 landmarks                         ║
║    3. classifica com o .pkl do repo do Maycon Fidelis            ║
║    4. envia a classe via POST /api/postura para o ESP32          ║
║                                                                  ║
║  O repo do projeto_IA2 NÃO precisa ser modificado — só clonado.  ║
╠══════════════════════════════════════════════════════════════════╣
║  Dependências (pip install):                                     ║
║    pip install opencv-python mediapipe scikit-learn numpy        ║
║    pip install requests                                          ║
║                                                                  ║
║  Como rodar:                                                     ║
║    1. git clone https://github.com/Maycon-Fidelis/projeto_IA2    ║
║       (em qualquer pasta, ex: C:\\Users\\User\\Downloads\\iot)   ║
║    2. python bridge.py                                           ║
║                                                                  ║
║    Tecle Q na janela de preview para sair.                       ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import time
import pickle
import argparse
from pathlib import Path

import cv2
import numpy as np
import requests
import mediapipe as mp

# ════════════════════════════════════════════════════════════════════
#  CONFIGURAÇÕES PADRÃO — você pode sobrescrever via linha de comando
# ════════════════════════════════════════════════════════════════════
DEFAULT_ESP32_URL  = "http://192.168.4.1"      # IP FIXO do ESP na rede dele (AP)
DEFAULT_MODEL_PATH = r"C:\Users\User\Downloads\arthur\modular\modelos\postura.pkl"
DEFAULT_INTERVAL   = 2.5                        # mais devagar = menos carga no ESP
SNAPSHOT_TIMEOUT   = 6.0                         # folga p/ o ESP entregar a foto
POST_TIMEOUT       = 3.0                         # folga p/ enviar ao chat
MIN_CONFIDENCE     = 0.70                       # só envia se confiança >= 70%
COOLDOWN_SAME_CLASS = 5.0                       # repete a mesma classe no chat
                                                # no máximo a cada 5s
# ════════════════════════════════════════════════════════════════════


def load_model(path: str):
    """Carrega o modelo .pkl treinado pelo projeto modular (TREINAR.bat)."""
    p = Path(path)
    if not p.exists():
        print(f"[ERRO] Modelo não encontrado em: {p.absolute()}")
        print(f"[DICA] Rode o TREINAR.bat primeiro para gerar o postura.pkl")
        sys.exit(1)

    with open(p, "rb") as f:
        data = pickle.load(f)

    # O projeto modular salva {"modelo": ..., "classes": ...}.
    # Outros projetos salvam o modelo cru. Aceita os dois formatos.
    if isinstance(data, dict) and "modelo" in data:
        model = data["modelo"]
    else:
        model = data

    print(f"[OK] Modelo carregado: {p.name}")
    print(f"[OK] Classes:          {list(model.classes_)}")
    return model


def fetch_snapshot(url: str, timeout: float = SNAPSHOT_TIMEOUT):
    """Busca um JPEG do ESP32 e converte pra imagem OpenCV (BGR)."""
    try:
        # Connection: close -> o ESP fecha a conexão após responder, evitando
        # que sobrem conexões "keep-alive" abertas e esgotem os sockets dele.
        r = requests.get(f"{url}/api/snapshot", timeout=timeout,
                         headers={"Connection": "close"})
        r.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"[ERRO] Snapshot falhou: {e}")
        return None

    arr = np.frombuffer(r.content, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERRO] Resposta não é JPEG válido ({len(r.content)} bytes)")
    return img


def classify_frame(frame, pose_processor, model):
    """Roda MediaPipe + modelo no frame. Retorna (classe, confiança, landmarks)."""
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_processor.process(image_rgb)

    if not results.pose_landmarks:
        return None, 0.0, None

    landmarks = results.pose_landmarks.landmark
    row = np.array([[lm.x, lm.y, lm.z, lm.visibility]
                    for lm in landmarks]).flatten()
    X = row.reshape(1, -1)

    probs = model.predict_proba(X)[0]
    idx = int(np.argmax(probs))
    return str(model.classes_[idx]), float(probs[idx]), results


def post_classification(url: str, label: str, confidence: float, timeout: float = POST_TIMEOUT):
    """Manda a classificação pro ESP32 (que vai aparecer no chat)."""
    try:
        r = requests.post(
            f"{url}/api/postura",
            json={"class": label, "confidence": confidence},
            timeout=timeout,
            headers={"Connection": "close"},
        )
        r.raise_for_status()
        return True
    except requests.exceptions.RequestException as e:
        print(f"[ERRO] POST /api/postura: {e}")
        return False


def draw_overlay(frame, results, label: str | None, confidence: float):
    """Desenha landmarks + texto da classificação na janela de preview."""
    mp_drawing = mp.solutions.drawing_utils
    mp_pose    = mp.solutions.pose

    if results and results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
        )

    text = "(sem pessoa)" if label is None else f"{label}  {confidence*100:.0f}%"
    color = (0, 255, 0) if confidence >= MIN_CONFIDENCE else (0, 200, 255)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Bridge ESP32-CAM <-> classificador de postura")
    parser.add_argument("--url",      default=DEFAULT_ESP32_URL,
                        help=f"URL do ESP32 (padrão: {DEFAULT_ESP32_URL})")
    parser.add_argument("--model",    default=DEFAULT_MODEL_PATH,
                        help=f"Caminho do .pkl (padrão: {DEFAULT_MODEL_PATH})")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                        help=f"Segundos entre classificações (padrão: {DEFAULT_INTERVAL})")
    parser.add_argument("--no-preview", action="store_true",
                        help="Não mostra a janela de preview do OpenCV")
    args = parser.parse_args()

    print(f"[CFG] ESP32      = {args.url}")
    print(f"[CFG] Modelo     = {args.model}")
    print(f"[CFG] Intervalo  = {args.interval}s")
    print(f"[CFG] Preview    = {'desligado' if args.no_preview else 'ligado'}")
    print()

    model = load_model(args.model)

    # MediaPipe Pose — mesma config usada no testar_modelo.py do repo
    mp_pose = mp.solutions.pose
    pose_processor = mp_pose.Pose(
        min_detection_confidence=0.4,
        min_tracking_confidence=0.4,
        model_complexity=0,   # mais leve, ESP-CAM já mostra mais que suficiente
    )

    last_sent_label = None
    last_sent_time  = 0.0

    print("[OK] Bridge rodando. Ctrl+C ou Q (na janela) para sair.\n")

    try:
        while True:
            t0 = time.time()
            frame = fetch_snapshot(args.url)

            if frame is None:
                time.sleep(args.interval)
                continue

            label, conf, results = classify_frame(frame, pose_processor, model)

            ts = time.strftime("%H:%M:%S")
            if label is None:
                print(f"[{ts}] sem pessoa detectada")
            else:
                print(f"[{ts}] {label:12} ({conf*100:5.1f}%)", end="")

                should_send = (
                    conf >= MIN_CONFIDENCE
                    and (label != last_sent_label
                         or (time.time() - last_sent_time) > COOLDOWN_SAME_CLASS)
                )

                if should_send:
                    ok = post_classification(args.url, label, conf)
                    if ok:
                        last_sent_label = label
                        last_sent_time  = time.time()
                        print("  → enviado ao chat")
                    else:
                        print("  → falha ao enviar")
                else:
                    print("  (sem mudança, não envia)")

            # Preview opcional
            if not args.no_preview:
                draw_overlay(frame, results, label, conf)
                cv2.imshow("ESP32-CAM bridge — Q para sair", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Mantém o ritmo do intervalo configurado
            elapsed = time.time() - t0
            sleep_for = max(0.0, args.interval - elapsed)
            time.sleep(sleep_for)

    except KeyboardInterrupt:
        print("\n[CTRL-C] Encerrando.")
    finally:
        pose_processor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
