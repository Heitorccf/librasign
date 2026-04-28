# -*- coding: utf-8 -*-
import argparse
import csv
import os
import time
import uuid
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import cv2
import mediapipe as mp
import numpy as np

from camera import (
    list_camera_candidates,
    open_camera,
    print_camera_candidates,
    read_frame_with_retry,
)
from features import DEFAULT_TARGET_HAND, normalize_landmarks, swap_handedness_label

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)


DATA_DIR = Path("data/landmarks")
METADATA_PATH = Path("data/landmarks_metadata.csv")
CAPTURE_LIMIT = 1000
DEFAULT_CAMERA_INDEX = 1
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
SAMPLE_INTERVAL_SECONDS = 0.08
MIN_DIVERSITY_DELTA = 0.008
GROUP_SIZE = 50
SESSION_ID = uuid.uuid4().hex[:12]

METADATA_FIELDS = [
    "label",
    "row_index",
    "csv_file",
    "session_id",
    "group_id",
    "camera_index",
    "handedness",
    "handedness_score",
    "timestamp",
]


def append_metadata(row):
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not METADATA_PATH.exists()
    with METADATA_PATH.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def existing_sample_count(csv_path):
    try:
        with csv_path.open("r") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def parse_args():
    parser = argparse.ArgumentParser(description="Captura landmarks para o dataset do LibraSign.")
    parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX, help="Índice da câmera.")
    parser.add_argument("--width", type=int, default=FRAME_WIDTH, help="Largura da captura.")
    parser.add_argument("--height", type=int, default=FRAME_HEIGHT, help="Altura da captura.")
    parser.add_argument("--fps", type=int, default=30, help="FPS solicitado à câmera.")
    parser.add_argument(
        "--camera-backend",
        choices=("auto", "any", "v4l2"),
        default="auto",
        help="Backend do OpenCV para captura.",
    )
    parser.add_argument(
        "--fourcc",
        default="MJPG",
        help="Formato solicitado à câmera. Use '' para não configurar.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=45,
        help="Tentativas de leitura antes de desistir da câmera.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Lista/testa índices de câmera e encerra.",
    )
    parser.add_argument(
        "--max-camera-index",
        type=int,
        default=6,
        help="Maior índice testado por --list-cameras.",
    )
    parser.add_argument(
        "--target-hand",
        choices=("Left", "Right", "none"),
        default=DEFAULT_TARGET_HAND,
        help="Mão usada como referência para medir diversidade das amostras.",
    )
    parser.add_argument(
        "--swap-handedness-labels",
        action="store_true",
        help="Inverte Left/Right caso a câmera reporte a mão ao contrário.",
    )
    return parser.parse_args()


args = parse_args()
target_hand = None if args.target_hand == "none" else args.target_hand
if args.list_cameras:
    rows = list_camera_candidates(
        max_index=args.max_camera_index,
        width=args.width,
        height=args.height,
        fps=args.fps,
        backend=args.camera_backend,
        fourcc=args.fourcc,
    )
    print_camera_candidates(rows)
    exit()

camera_index = args.camera

print(f"[INFO] Abrindo câmera {camera_index}")
cap = open_camera(
    camera_index,
    args.width,
    args.height,
    args.fps,
    backend=args.camera_backend,
    fourcc=args.fourcc,
)

if not cap.isOpened():
    print(f"[ERRO] Não foi possível abrir a câmera {camera_index}, verifique a conexão e as permissões")
    exit()

ret, frame = read_frame_with_retry(cap, attempts=args.warmup_frames)
if not ret:
    print(
        f"[ERRO] A câmera {camera_index} abriu, mas não entregou frames. "
        "Rode: python src/capture.py --list-cameras"
    )
    cap.release()
    exit()

hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_drawing = mp.solutions.drawing_utils

WINDOW_NAME = "Captura de Landmarks - LIBRAS"
cv2.namedWindow(WINDOW_NAME)

is_capturing = False
current_label = None
capture_count = 0
last_capture_time = 0.0
last_saved_normalized_by_label = {}

print("-" * 50)
print("Ferramenta de Captura de Landmarks - LIBRAS")
print(f"SESSÃO: {SESSION_ID}")
print("INSTRUÇÕES:")
print(" > Pressione uma letra (A-Z) para iniciar a captura")
print(" > Pressione 'ESPACO' para pausar ou retomar")
print(" > Pressione 'ESC' para sair")
print("-" * 50)


while True:
    if frame is None:
        ret, frame = read_frame_with_retry(cap, attempts=5, delay=0.02)
    if not ret:
        print("[AVISO] Frame da câmera não pôde ser lido, encerrando")
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image_rgb.flags.writeable = False
    results = hands.process(image_rgb)
    image_rgb.flags.writeable = True

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
        handedness = "unknown"
        handedness_score = 0.0
        if results.multi_handedness:
            classification = results.multi_handedness[0].classification[0]
            handedness = classification.label
            handedness_score = classification.score
        if args.swap_handedness_labels:
            handedness = swap_handedness_label(handedness)

        if is_capturing and current_label and capture_count < CAPTURE_LIMIT:
            now = time.monotonic()
            enough_time = (now - last_capture_time) >= SAMPLE_INTERVAL_SECONDS

            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            normalized = normalize_landmarks(
                coords,
                handedness=handedness,
                target_hand=target_hand,
            )
            previous = last_saved_normalized_by_label.get(current_label)
            enough_motion = previous is None or np.linalg.norm(normalized - previous) >= MIN_DIVERSITY_DELTA

            if enough_time and enough_motion:
                try:
                    DATA_DIR.mkdir(parents=True, exist_ok=True)
                    csv_path = DATA_DIR / f"{current_label}.csv"
                    row_index = capture_count
                    group_id = f"{SESSION_ID}:{current_label}:{row_index // GROUP_SIZE}"

                    with csv_path.open("a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(coords)

                    append_metadata(
                        {
                            "label": current_label,
                            "row_index": row_index,
                            "csv_file": os.fspath(csv_path),
                            "session_id": SESSION_ID,
                            "group_id": group_id,
                            "camera_index": camera_index,
                            "handedness": handedness,
                            "handedness_score": f"{handedness_score:.6f}",
                            "timestamp": time.time(),
                        }
                    )

                    capture_count += 1
                    last_capture_time = now
                    last_saved_normalized_by_label[current_label] = normalized
                except Exception as e:
                    print(f"[ERRO] Falha ao salvar os dados: {e}")

    if current_label:
        if capture_count >= CAPTURE_LIMIT:
            is_capturing = False
            status_text = f"CLASSE '{current_label}' COMPLETA ({capture_count}/{CAPTURE_LIMIT})"
        elif is_capturing:
            status_text = f"GRAVANDO '{current_label}' ({capture_count}/{CAPTURE_LIMIT})"
        else:
            status_text = f"PAUSADO '{current_label}' ({capture_count}/{CAPTURE_LIMIT})"
    else:
        status_text = "Ocioso, escolha uma letra para iniciar"

    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(5) & 0xFF

    if key == 27:
        break
    if key == 32:
        if current_label:
            is_capturing = not is_capturing
    elif (ord("a") <= key <= ord("z")) or (ord("A") <= key <= ord("Z")):
        current_label = chr(key).upper()
        csv_path = DATA_DIR / f"{current_label}.csv"
        capture_count = existing_sample_count(csv_path)
        last_capture_time = 0.0

        if capture_count < CAPTURE_LIMIT:
            is_capturing = True
            print(f"\n[INFO] Iniciando captura para '{current_label}', capturas existentes: {capture_count}")
        else:
            is_capturing = False
            print(f"\n[AVISO] Classe '{current_label}' já atingiu o limite de {CAPTURE_LIMIT} amostras")

    ret, frame = cap.read()

print("[INFO] Encerrando aplicação")
hands.close()
cap.release()
cv2.destroyAllWindows()
