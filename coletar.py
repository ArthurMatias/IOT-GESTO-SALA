"""
Coleta dados de pose para qualquer movimento.

Uso:
    python coletar.py <nome_movimento> <classe1> <classe2> [classe3 ...]
    python coletar.py pular chao no_ar
    python coletar.py sentar em_pe sentado

Controles:
    1, 2, 3...  Salvar frame com a classe correspondente
    q           Sair e salvar CSV
"""
import sys
import os
import csv
import cv2
import mediapipe as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, CAMERA_ID, POSE_COMPLEXITY, POSE_DETECTION_CONFIDENCE, POSE_TRACKING_CONFIDENCE


def extrair_landmarks(results):
    row = []
    for lm in results.pose_landmarks.landmark:
        row.extend([lm.x, lm.y, lm.z, lm.visibility])
    return row


def coletar(nome_movimento: str, classes: list[str]):
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, f"{nome_movimento}.csv")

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

    contagem = {c: 0 for c in classes}
    registros = []

    key_map = {str(i + 1): classe for i, classe in enumerate(classes[:9])}

    print(f"\nMovimento: {nome_movimento}")
    print("Classes e teclas:")
    for k, c in key_map.items():
        print(f"  [{k}] → {c}")
    print("  [q] → sair e salvar\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            draw.draw_landmarks(frame, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)

        h, w = frame.shape[:2]

        cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
        cv2.putText(frame, nome_movimento, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        y = 80
        for k, c in key_map.items():
            texto = f"[{k}] {c}: {contagem[c]}"
            cv2.putText(frame, texto, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 100), 2)
            y += 28

        cv2.imshow("Coletar Dados", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        classe_escolhida = key_map.get(chr(key))
        if classe_escolhida and results.pose_landmarks:
            landmarks = extrair_landmarks(results)
            registros.append([classe_escolhida] + landmarks)
            contagem[classe_escolhida] += 1
            print(f"  Salvo: {classe_escolhida} (total: {contagem[classe_escolhida]})")

    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    if not registros:
        print("Nenhum dado coletado.")
        return

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["classe"] + [f"{coord}{i}" for i in range(1, 34) for coord in ["x", "y", "z", "v"]])
        writer.writerows(registros)

    total = sum(contagem.values())
    print(f"\nSalvo em: {csv_path}")
    print(f"Total de amostras: {total}")
    for c, n in contagem.items():
        print(f"  {c}: {n}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)

    nome = sys.argv[1]
    clss = sys.argv[2:]
    coletar(nome, clss)
