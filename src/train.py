# -*- coding: utf-8 -*-
import argparse
import json
import os
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from features import (
    DEFAULT_TARGET_HAND,
    FEATURE_VERSION,
    RAW_FEATURE_COUNT,
    augment_normalized_landmarks,
    features_from_normalized_landmarks,
    normalize_landmarks,
)


DEFAULT_IGNORED_LABELS = {"nenhum"}


def parse_args():
    parser = argparse.ArgumentParser(description="Treina o classificador do LibraSign.")
    parser.add_argument("--data-dir", default="data/landmarks", help="Diretório local com CSVs de landmarks.")
    parser.add_argument("--models-dir", default="models", help="Diretório de saída dos artefatos.")
    parser.add_argument(
        "--use-kaggle",
        action="store_true",
        help="Usa o dataset público do Kaggle mesmo quando houver dados locais.",
    )
    parser.add_argument(
        "--combine-kaggle",
        action="store_true",
        help="Combina o dataset local com o dataset público do Kaggle.",
    )
    parser.add_argument(
        "--model",
        choices=("mlp", "logistic", "extra_trees", "hgb", "svc", "auto"),
        default="mlp",
        help="Modelo final. Use 'auto' para comparar opções rápidas e escolher a melhor.",
    )
    parser.add_argument("--folds", type=int, default=5, help="Quantidade máxima de folds da validação cruzada.")
    parser.add_argument("--max-iter", type=int, default=500, help="Máximo de iterações para MLP/logistic/HGB.")
    parser.add_argument("--alpha", type=float, default=0.001, help="Regularização L2 da MLP.")
    parser.add_argument(
        "--augment-copies",
        type=int,
        default=0,
        help="Cópias sintéticas por amostra, aplicadas só no treino de cada fold.",
    )
    parser.add_argument(
        "--augment-noise",
        type=float,
        default=0.01,
        help="Desvio padrão do ruído usado em aumento de dados.",
    )
    parser.add_argument(
        "--ignore-label",
        action="append",
        default=[],
        help="Rótulo a ignorar. Pode ser usado múltiplas vezes.",
    )
    parser.add_argument(
        "--target-hand",
        choices=("Left", "Right", "none"),
        default=DEFAULT_TARGET_HAND,
        help="Mão usada como referência. Amostras da outra mão são espelhadas.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    target_hand = None if args.target_hand == "none" else args.target_hand
    ignored_labels = {label.lower() for label in DEFAULT_IGNORED_LABELS}
    ignored_labels.update(label.lower() for label in args.ignore_label)

    print("[INFO] Carregando datasets de landmarks")
    datasets = resolve_datasets(args, ignored_labels)
    if not datasets:
        raise ValueError(
            "Nenhum dataset encontrado. Capture dados com src/capture.py ou use --use-kaggle."
        )

    X_raw, y_raw, groups, handedness_raw, dataset_summary = load_datasets(
        datasets,
        ignored_labels,
    )
    if len(X_raw) == 0:
        raise ValueError("Nenhuma amostra válida foi carregada após aplicar os filtros.")

    class_counts = Counter(y_raw)
    print(f"[INFO] Amostras carregadas: {len(X_raw)}")
    print(f"[INFO] Classes: {len(class_counts)}")
    print("[INFO] Contagem por classe:")
    for label, count in sorted(class_counts.items()):
        print(f"  - {label}: {count}")

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    class_names = encoder.classes_

    min_class_count = min(class_counts.values())
    n_splits = min(args.folds, min_class_count)
    if n_splits < 2:
        raise ValueError("Cada classe precisa ter ao menos 2 amostras para validação cruzada.")

    print("[INFO] Normalizando landmarks e extraindo features geométricas")
    X_normalized = normalize_landmarks(
        X_raw,
        handedness=handedness_raw,
        target_hand=target_hand,
    )
    groups = np.asarray(groups)

    model_names = ("mlp", "logistic", "extra_trees") if args.model == "auto" else (args.model,)
    results = {}
    best_name = None
    best_score = -np.inf
    best_report = None
    best_confusion = None
    best_predictions = None
    best_truth = None
    split_strategy = None

    for model_name in model_names:
        print(f"[INFO] Avaliando modelo: {model_name}")
        evaluation = evaluate_model(
            model_name=model_name,
            X_normalized=X_normalized,
            y=y,
            groups=groups,
            class_names=class_names,
            n_splits=n_splits,
            args=args,
        )
        results[model_name] = evaluation["metrics"]
        split_strategy = evaluation["split_strategy"]
        mean_f1 = evaluation["metrics"]["f1_macro_mean"]
        mean_acc = evaluation["metrics"]["accuracy_mean"]
        print(
            f"[RESULTADO] {model_name}: acurácia {mean_acc * 100:.2f}% | "
            f"F1 macro {mean_f1 * 100:.2f}%"
        )

        if mean_f1 > best_score:
            best_score = mean_f1
            best_name = model_name
            best_report = evaluation["classification_report"]
            best_confusion = evaluation["confusion_matrix"]
            best_predictions = evaluation["all_y_pred"]
            best_truth = evaluation["all_y_true"]

    print(f"[INFO] Treinando modelo final: {best_name}")
    final_model = build_pipeline(best_name, args)
    X_final, y_final = build_training_matrix(
        X_normalized=X_normalized,
        y=y,
        augment_copies=args.augment_copies,
        augment_noise=args.augment_noise,
        random_state=42,
    )
    final_model.fit(X_final, y_final)

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": final_model,
        "classes": class_names,
        "feature_version": FEATURE_VERSION,
        "selected_model": best_name,
        "target_hand": target_hand,
    }

    with (models_dir / "model.pkl").open("wb") as f:
        pickle.dump(bundle, f)

    np.save(models_dir / "classes.npy", class_names)
    np.save(models_dir / "confusion_matrix.npy", best_confusion)
    np.save(models_dir / "confusion_matrix_normalized.npy", normalize_confusion(best_confusion))

    report_text = classification_report(
        best_truth,
        best_predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        zero_division=0,
    )
    (models_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    with (models_dir / "classification_report.json").open("w", encoding="utf-8") as f:
        json.dump(best_report, f, ensure_ascii=False, indent=2)

    metrics = {
        "feature_version": FEATURE_VERSION,
        "selected_model": best_name,
        "split_strategy": split_strategy,
        "ignored_labels": sorted(ignored_labels),
        "target_hand": target_hand,
        "dataset": dataset_summary,
        "class_counts": dict(sorted(class_counts.items())),
        "models": results,
    }
    with (models_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("-" * 30)
    print(f"[RESULTADO] Melhor modelo: {best_name}")
    print(f"[INFO] Artefatos salvos em: {models_dir}")
    print("[INFO] Treinamento concluído")


def resolve_datasets(args, ignored_labels):
    datasets = []
    local_dir = Path(args.data_dir)
    local_has_data = has_landmark_csvs(local_dir, ignored_labels)

    if args.use_kaggle or args.combine_kaggle or not local_has_data:
        print("[INFO] Baixando o dataset público 'heitorccf/librasign' do Kaggle Hub")
        cache_dir = Path(".cache/kagglehub").resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("KAGGLEHUB_CACHE", os.fspath(cache_dir))
        import kagglehub

        kaggle_dataset_path = Path(kagglehub.dataset_download("heitorccf/librasign"))
        datasets.append(("kaggle", kaggle_dataset_path / "landmarks"))

    if local_has_data and (args.combine_kaggle or not args.use_kaggle):
        datasets.append(("local", local_dir))

    return datasets


def has_landmark_csvs(data_dir, ignored_labels):
    if not data_dir.exists():
        return False
    for path in data_dir.glob("*.csv"):
        label = path.stem
        if label.lower() not in ignored_labels and "metadata" not in label.lower():
            return True
    return False


def load_datasets(datasets, ignored_labels):
    all_X = []
    all_y = []
    all_groups = []
    all_handedness = []
    summary = {}

    for source_name, data_dir in datasets:
        metadata = load_metadata(data_dir)
        source_count = 0
        print(f"[INFO] Lendo dados de {source_name}: {data_dir}")

        for path in sorted(data_dir.glob("*.csv")):
            label = path.stem
            if label.lower() in ignored_labels or "metadata" in label.lower():
                print(f"[INFO] Ignorando classe '{label}'")
                continue

            values, original_indexes = read_landmark_csv(path)
            if len(values) == 0:
                print(f"[AVISO] Arquivo sem amostras válidas: {path}")
                continue

            all_X.append(values)
            all_y.extend([label] * len(values))
            source_count += len(values)

            for row_index in original_indexes:
                metadata_row = metadata.get((label, int(row_index)), {})
                group_id = metadata_row.get("group_id")
                handedness = metadata_row.get("handedness", "unknown")
                if group_id is None:
                    group_id = f"{source_name}:{label}:row-{int(row_index)}"
                else:
                    group_id = f"{source_name}:{group_id}"
                all_groups.append(group_id)
                all_handedness.append(handedness)

        summary[source_name] = {
            "path": os.fspath(data_dir),
            "samples": source_count,
        }

    if not all_X:
        return np.empty((0, RAW_FEATURE_COUNT)), [], [], [], summary

    return (
        np.vstack(all_X),
        np.asarray(all_y),
        np.asarray(all_groups),
        np.asarray(all_handedness),
        summary,
    )


def read_landmark_csv(path):
    df = pd.read_csv(path, header=None)
    if df.shape[1] < RAW_FEATURE_COUNT:
        print(f"[AVISO] Ignorando {path}: esperado {RAW_FEATURE_COUNT} colunas, encontrado {df.shape[1]}")
        return np.empty((0, RAW_FEATURE_COUNT), dtype=np.float32), np.array([], dtype=int)

    numeric = df.iloc[:, :RAW_FEATURE_COUNT].apply(pd.to_numeric, errors="coerce")
    valid_mask = ~numeric.isna().any(axis=1)
    values = numeric.loc[valid_mask].to_numpy(dtype=np.float32)
    original_indexes = numeric.index[valid_mask].to_numpy(dtype=int)
    return values, original_indexes


def load_metadata(data_dir):
    metadata = {}
    candidates = [
        data_dir / "metadata.csv",
        data_dir / "landmarks_metadata.csv",
        data_dir.parent / "landmarks_metadata.csv",
    ]

    for path in candidates:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            print(f"[AVISO] Não foi possível ler metadados {path}: {exc}")
            continue

        required = {"label", "row_index"}
        if not required.issubset(df.columns):
            continue

        for row in df.itertuples(index=False):
            try:
                row_dict = row._asdict()
                metadata[(str(row.label), int(row.row_index))] = {
                    "group_id": row_dict.get("group_id"),
                    "handedness": row_dict.get("handedness", "unknown"),
                }
            except (TypeError, ValueError):
                continue

    return metadata


def evaluate_model(model_name, X_normalized, y, groups, class_names, n_splits, args):
    splits, split_strategy = make_splits(y, groups, n_splits)
    accuracies = []
    f1_scores = []
    all_y_true = []
    all_y_pred = []

    for fold_index, (train_index, test_index) in enumerate(splits, start=1):
        X_train, y_train = build_training_matrix(
            X_normalized=X_normalized[train_index],
            y=y[train_index],
            augment_copies=args.augment_copies,
            augment_noise=args.augment_noise,
            random_state=42 + fold_index,
        )
        X_test = features_from_normalized_landmarks(X_normalized[test_index])
        y_test = y[test_index]

        model = build_pipeline(model_name, args)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        accuracies.append(accuracy)
        f1_scores.append(f1_macro)
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)

        print(
            f"  Fold {fold_index}/{len(splits)}: "
            f"acurácia {accuracy * 100:.2f}% | F1 macro {f1_macro * 100:.2f}%"
        )

    all_y_true = np.asarray(all_y_true)
    all_y_pred = np.asarray(all_y_pred)
    conf_matrix = confusion_matrix(
        all_y_true,
        all_y_pred,
        labels=np.arange(len(class_names)),
    )
    report = classification_report(
        all_y_true,
        all_y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "split_strategy": split_strategy,
        "all_y_true": all_y_true,
        "all_y_pred": all_y_pred,
        "confusion_matrix": conf_matrix,
        "classification_report": report,
        "metrics": {
            "accuracy_mean": float(np.mean(accuracies)),
            "accuracy_std": float(np.std(accuracies)),
            "f1_macro_mean": float(np.mean(f1_scores)),
            "f1_macro_std": float(np.std(f1_scores)),
            "folds": [
                {
                    "accuracy": float(acc),
                    "f1_macro": float(f1),
                }
                for acc, f1 in zip(accuracies, f1_scores)
            ],
        },
    }


def make_splits(y, groups, n_splits):
    unique_groups = np.unique(groups)
    repeated_groups = len(unique_groups) < len(groups)

    if repeated_groups and len(unique_groups) >= n_splits:
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
            splits = list(splitter.split(np.zeros(len(y)), y, groups))
            return splits, "StratifiedGroupKFold"
        except ValueError as exc:
            print(f"[AVISO] Validação por grupos indisponível: {exc}")

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    return list(splitter.split(np.zeros(len(y)), y)), "StratifiedKFold"


def build_training_matrix(X_normalized, y, augment_copies, augment_noise, random_state):
    X_features = features_from_normalized_landmarks(X_normalized)
    if augment_copies <= 0:
        return X_features, y

    augmented = augment_normalized_landmarks(
        X_normalized,
        copies=augment_copies,
        noise_std=augment_noise,
        random_state=random_state,
    )
    X_augmented = features_from_normalized_landmarks(augmented)
    y_augmented = np.tile(y, augment_copies)

    return np.vstack((X_features, X_augmented)), np.concatenate((y, y_augmented))


def build_pipeline(model_name, args):
    if model_name == "mlp":
        estimator = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=args.max_iter,
            random_state=42,
            alpha=args.alpha,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
    elif model_name == "logistic":
        estimator = LogisticRegression(
            max_iter=args.max_iter,
            class_weight="balanced",
            n_jobs=-1,
        )
    elif model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
    elif model_name == "hgb":
        estimator = HistGradientBoostingClassifier(
            max_iter=args.max_iter,
            random_state=42,
        )
    elif model_name == "svc":
        estimator = SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=42,
        )
    else:
        raise ValueError(f"Modelo desconhecido: {model_name}")

    return make_pipeline(StandardScaler(), estimator)


def normalize_confusion(matrix):
    matrix = matrix.astype(np.float64)
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return matrix / row_sums


if __name__ == "__main__":
    main()
