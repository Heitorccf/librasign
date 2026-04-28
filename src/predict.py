# -*- coding: utf-8 -*-
import argparse
import os
import pickle
import time
from collections import deque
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
from features import (
    DEFAULT_TARGET_HAND,
    FEATURE_VERSION,
    extract_landmark_features,
    normalize_landmarks,
    swap_handedness_label,
)

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Executa o reconhecimento em tempo real do LibraSign."
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Diretório com os artefatos treinados.",
    )
    parser.add_argument(
        "--camera", type=int, default=1, help="Índice da câmera."
    )
    parser.add_argument(
        "--width", type=int, default=640, help="Largura da captura."
    )
    parser.add_argument(
        "--height", type=int, default=480, help="Altura da captura."
    )
    parser.add_argument(
        "--fps", type=int, default=30, help="FPS solicitado à câmera."
    )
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
        "--history-size",
        type=int,
        default=10,
        help="Janela de suavização temporal.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.75, help="Confiança média mínima."
    )
    parser.add_argument(
        "--confirmation-time",
        type=float,
        default=2.0,
        help="Tempo para confirmar uma letra.",
    )
    parser.add_argument(
        "--detection-confidence",
        type=float,
        default=0.7,
        help="Confiança mínima do detector.",
    )
    parser.add_argument(
        "--tracking-confidence",
        type=float,
        default=0.7,
        help="Confiança mínima do rastreamento.",
    )
    parser.add_argument(
        "--model-complexity",
        type=int,
        choices=(0, 1),
        default=0,
        help="Complexidade do MediaPipe Hands.",
    )
    parser.add_argument(
        "--target-hand",
        choices=("Left", "Right", "none"),
        default=DEFAULT_TARGET_HAND,
        help="Mão usada como referência do modelo. Use 'none' para desativar.",
    )
    parser.add_argument(
        "--swap-handedness-labels",
        action="store_true",
        help="Inverte Left/Right caso a câmera reporte a mão ao contrário.",
    )
    parser.add_argument(
        "--draw-landmarks", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--show-fps", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def main():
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
        return

    predictor = load_predictor(Path(args.models_dir))

    print(f"[INFO] Abrindo câmera {args.camera}")
    cap = open_camera(
        args.camera,
        args.width,
        args.height,
        args.fps,
        backend=args.camera_backend,
        fourcc=args.fourcc,
    )

    if not cap.isOpened():
        print(
            f"[ERRO] Não foi possível abrir a câmera {args.camera}, verifique a conexão"
        )
        return

    ret, frame = read_frame_with_retry(cap, attempts=args.warmup_frames)
    if not ret:
        print(
            f"[ERRO] A câmera {args.camera} abriu, mas não entregou frames. "
            "Rode: python src/predict.py --list-cameras"
        )
        cap.release()
        return

    hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=args.model_complexity,
        min_detection_confidence=args.detection_confidence,
        min_tracking_confidence=args.tracking_confidence,
    )
    mp_draw = mp.solutions.drawing_utils

    probability_history = deque(maxlen=args.history_size)
    sentence = []
    stable_letter_start_time = None
    current_stable_letter = ""
    letter_confirmed = False

    window_name = "Librasign - Tradutor de LIBRAS"
    cv2.namedWindow(window_name)

    frame_counter = 0
    fps = 0.0
    fps_timer = time.monotonic()

    print("[INFO] Sistema pronto, pressione 'ESC' para sair")

    while True:
        if frame is None:
            ret, frame = read_frame_with_retry(cap, attempts=5, delay=0.02)
        if not ret:
            print("[AVISO] Frame da câmera não pôde ser lido, encerrando")
            break

        H, W, _ = frame.shape
        frame = cv2.flip(frame, 1)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image_rgb.flags.writeable = False
        result = hands.process(image_rgb)
        image_rgb.flags.writeable = True

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            if args.draw_landmarks:
                mp_draw.draw_landmarks(
                    frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS
                )

            coords_raw = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
            ).flatten()
            handedness = detected_handedness(result)
            if args.swap_handedness_labels:
                handedness = swap_handedness_label(handedness)
            probabilities = predictor.predict_proba(
                coords_raw,
                handedness=handedness,
                target_hand=target_hand,
            )
            probability_history.append(probabilities)
        else:
            probability_history.clear()

        smoothed_label, smoothed_confidence = smooth_prediction(
            probability_history,
            predictor.class_names,
            args.threshold,
        )

        now = time.monotonic()
        if smoothed_label and smoothed_label != current_stable_letter:
            current_stable_letter = smoothed_label
            stable_letter_start_time = now
            letter_confirmed = False
        elif smoothed_label and smoothed_label == current_stable_letter:
            elapsed = now - stable_letter_start_time
            if not letter_confirmed and elapsed >= args.confirmation_time:
                sentence.append(current_stable_letter)
                letter_confirmed = True
        elif not smoothed_label:
            current_stable_letter = ""
            stable_letter_start_time = None
            letter_confirmed = False

        display_text = build_status_text(
            current_stable_letter,
            letter_confirmed,
            smoothed_confidence,
        )
        draw_status(
            frame,
            display_text,
            stable_letter_start_time,
            args.confirmation_time,
        )

        if args.show_fps:
            frame_counter += 1
            elapsed = now - fps_timer
            if elapsed >= 1.0:
                fps = frame_counter / elapsed
                frame_counter = 0
                fps_timer = now
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (W - 130, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        cv2.rectangle(frame, (0, H - 60), (W, H), (0, 0, 0), -1)
        cv2.putText(
            frame,
            " ".join(sentence),
            (20, H - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(5) & 0xFF
        if key == 27:
            break
        if key in (8, 127) and sentence:
            sentence.pop()
        if key == ord("c"):
            sentence.clear()

        ret, frame = cap.read()

    print("[INFO] Encerrando aplicação")
    hands.close()
    cap.release()
    cv2.destroyAllWindows()


class Predictor:
    def __init__(
        self, model, class_names, feature_version, legacy_scaler=None
    ):
        self.model = model
        self.class_names = np.asarray(class_names)
        self.feature_version = feature_version
        self.legacy_scaler = legacy_scaler

    def predict_proba(
        self,
        raw_landmarks,
        handedness=None,
        target_hand=DEFAULT_TARGET_HAND,
    ):
        if self.feature_version == FEATURE_VERSION:
            features = extract_landmark_features(
                raw_landmarks,
                handedness=handedness,
                target_hand=target_hand,
            ).reshape(1, -1)
        else:
            normalized = normalize_landmarks(
                raw_landmarks,
                handedness=handedness,
                target_hand=target_hand,
            ).reshape(1, -1)
            features = self.legacy_scaler.transform(normalized)

        probabilities = self.model.predict_proba(features)[0].astype(
            np.float64
        )
        return remove_ignored_classes(probabilities, self.class_names)


def load_predictor(models_dir):
    print("[INFO] Carregando modelo, normalizador e classes")
    model_path = models_dir / "model.pkl"
    if model_path.exists():
        with model_path.open("rb") as f:
            bundle = pickle.load(f)
        return Predictor(
            model=bundle["model"],
            class_names=bundle["classes"],
            feature_version=bundle.get("feature_version", FEATURE_VERSION),
        )

    legacy_model_path = models_dir / "librasign_mlp.pkl"
    legacy_scaler_path = models_dir / "scaler.pkl"
    classes_path = models_dir / "classes.npy"
    if (
        legacy_model_path.exists()
        and legacy_scaler_path.exists()
        and classes_path.exists()
    ):
        print(
            "[AVISO] Usando artefatos antigos. Retreine com src/train.py para usar as novas features."
        )
        with legacy_model_path.open("rb") as f:
            model = pickle.load(f)
        with legacy_scaler_path.open("rb") as f:
            scaler = pickle.load(f)
        return Predictor(
            model=model,
            class_names=np.load(classes_path),
            feature_version="legacy-63",
            legacy_scaler=scaler,
        )

    raise FileNotFoundError(
        f"Nenhum modelo encontrado em {models_dir}. Execute: python src/train.py"
    )


def remove_ignored_classes(probabilities, class_names):
    probabilities = probabilities.copy()
    for index, class_name in enumerate(class_names):
        if str(class_name).lower() == "nenhum":
            probabilities[index] = 0.0

    total = probabilities.sum()
    if total > 0:
        probabilities /= total
    return probabilities


def detected_handedness(result):
    if not result.multi_handedness:
        return None
    return result.multi_handedness[0].classification[0].label


def smooth_prediction(probability_history, class_names, threshold):
    if not probability_history:
        return "", 0.0

    mean_probabilities = np.mean(np.vstack(probability_history), axis=0)
    prediction_index = int(np.argmax(mean_probabilities))
    confidence = float(mean_probabilities[prediction_index])

    if confidence < threshold:
        return "", confidence

    return str(class_names[prediction_index]), confidence


def build_status_text(current_stable_letter, letter_confirmed, confidence):
    if not current_stable_letter:
        return f"Aguardando gesto ({confidence * 100:.0f}%)"

    display_text = f"Gesto: {current_stable_letter} ({confidence * 100:.0f}%)"
    if letter_confirmed:
        display_text += " Confirmado"
    return display_text


def draw_status(
    frame, display_text, stable_letter_start_time, confirmation_time
):
    cv2.putText(
        frame,
        display_text,
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )

    if stable_letter_start_time:
        progress = (
            time.monotonic() - stable_letter_start_time
        ) / confirmation_time
        progress = min(max(progress, 0.0), 1.0)
        cv2.rectangle(
            frame, (10, 70), (10 + int(progress * 200), 90), (0, 255, 0), -1
        )


if __name__ == "__main__":
    main()
