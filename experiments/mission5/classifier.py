import argparse
import csv
import sys
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from team_audio import get_clip, CLASSES
from src.dsp_reference import features as extract_features

TEAM = 11
RANDOM_SEED = 11

REPORT_DIR = ROOT / "results" / "mission5" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = REPORT_DIR / "trained_classifier.npz"


# --------------------------------------------------
# Load Mission 4 board features and recreate the
# original float32 filtered laptop reference.
# --------------------------------------------------

def load_baseline():
    path = ROOT / "results" / "mission4" / "dataset" / "team11_features.npz"
    data = np.load(path)

    board = data["features"]
    labels = data["label"]
    clip_ids = data["clip_id"]

    laptop = np.zeros_like(board)

    for clip_id in np.unique(clip_ids):
        mask = clip_ids == clip_id

        audio = get_clip(
            TEAM,
            int(clip_id),
            fs=16000,
            antialias=True
        )

        reference = extract_features(audio, fs=16000)

        if len(reference) != np.sum(mask):
            raise ValueError(f"Frame mismatch for baseline clip {clip_id}")

        laptop[mask] = reference

    return {
        "board": board,
        "laptop": laptop,
        "labels": labels,
        "clip_ids": clip_ids
    }


# --------------------------------------------------
# Load additional Mission 5 configurations.
# --------------------------------------------------

def load_configuration(name):
    path = ROOT / "results" / "mission5" / "datasets" / f"{name}.npz"
    data = np.load(path)

    return {
        "board": data["board_features"],
        "laptop": data["laptop_features"],
        "labels": data["labels"],
        "clip_ids": data["clip_id"]
    }


# --------------------------------------------------
# Aggregate frame features into one vector per clip.
# 40 means + 40 standard deviations = 80 dimensions.
# --------------------------------------------------

def aggregate_clips(data):
    output = {}

    for clip_id in np.unique(data["clip_ids"]):
        mask = data["clip_ids"] == clip_id
        labels = np.unique(data["labels"][mask])

        if len(labels) != 1:
            raise ValueError(f"Inconsistent labels for clip {clip_id}")

        board_frames = data["board"][mask]
        laptop_frames = data["laptop"][mask]

        if len(board_frames) == 0:
            raise ValueError(f"No frames for clip {clip_id}")

        output[int(clip_id)] = {
            "label": str(labels[0]),
            "board": np.concatenate([
                board_frames.mean(axis=0),
                board_frames.std(axis=0)
            ]),
            "laptop": np.concatenate([
                laptop_frames.mean(axis=0),
                laptop_frames.std(axis=0)
            ])
        }

    return output


# --------------------------------------------------
# Create the same class-balanced split.
# 16 training clips + 8 test clips per class.
# --------------------------------------------------

def create_split(data):
    rng = np.random.default_rng(RANDOM_SEED)
    split = {"train": [], "test": []}

    for label in CLASSES:
        ids = sorted([
            clip_id
            for clip_id, item in data.items()
            if item["label"] == label
        ])

        if len(ids) != 24:
            raise ValueError(
                f"Expected 24 clips for {label}, found {len(ids)}"
            )

        shuffled = rng.permutation(ids)
        split["train"].extend(shuffled[:16].tolist())
        split["test"].extend(shuffled[16:].tolist())

    return split


# --------------------------------------------------
# Train centroids using training laptop features.
# Evaluate on laptop or board features.
# --------------------------------------------------

def fit_and_evaluate(data, split, test_source):
    train_ids = split["train"]
    test_ids = split["test"]

    X_train = np.array([data[i]["laptop"] for i in train_ids])
    y_train = np.array([data[i]["label"] for i in train_ids])

    X_test = np.array([data[i][test_source] for i in test_ids])
    y_test = np.array([data[i]["label"] for i in test_ids])

    # Standardisation using training data only.
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # Calculate class centroids.
    centroids = {}
    for label in CLASSES:
        centroids[label] = X_train[y_train == label].mean(axis=0)

    # Predict using Euclidean distance.
    predictions = []
    for vector in X_test:
        distances = {
            label: np.linalg.norm(vector - centroids[label])
            for label in CLASSES
        }
        predictions.append(min(distances, key=distances.get))

    predictions = np.array(predictions)
    accuracy = np.mean(predictions == y_test) * 100

    per_class = {}
    for label in CLASSES:
        mask = y_test == label
        per_class[label] = (
            np.mean(predictions[mask] == y_test[mask]) * 100
        )

    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for actual, predicted in zip(y_test, predictions):
        confusion[
            CLASSES.index(actual),
            CLASSES.index(predicted)
        ] += 1

    return accuracy, per_class, confusion, mean, std, centroids


# --------------------------------------------------
# Run the original four-configuration evaluation.
# Also save the baseline laptop-trained model.
# --------------------------------------------------

def run_evaluation():
    configurations = {
        "int16_16khz_filtered": load_baseline(),
        "int8_s1": load_configuration("int8_s1"),
        "int8_s025": load_configuration("int8_s025"),
        "int16_8khz_no_filter": load_configuration("8khz_no_filter")
    }

    first_data = aggregate_clips(configurations["int16_16khz_filtered"])
    split = create_split(first_data)

    split_path = REPORT_DIR / "classifier_clip_split.csv"
    with open(split_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "split"])

        for clip_id in split["train"]:
            writer.writerow([clip_id, "train"])

        for clip_id in split["test"]:
            writer.writerow([clip_id, "test"])

    results = []

    for name, raw_data in configurations.items():
        data = aggregate_clips(raw_data)
        print(f"\n===== {name} =====")

        for source in ["laptop", "board"]:
            (
                accuracy,
                per_class,
                confusion,
                mean,
                std,
                centroids
            ) = fit_and_evaluate(data, split, source)

            # Save the exact baseline laptop-trained model.
            # Test examples are not used to fit the model.
            if name == "int16_16khz_filtered" and source == "laptop":
                np.savez(
                    MODEL_PATH,
                    mean=mean,
                    std=std,
                    centroids=np.stack([
                        centroids[label] for label in CLASSES
                    ]),
                    classes=np.array(CLASSES),
                    train_ids=np.array(split["train"]),
                    test_ids=np.array(split["test"])
                )
                print(f"Saved trained model: {MODEL_PATH}")

            print(f"\nTest source: {source}")
            print(f"Overall accuracy: {accuracy:.2f}%")

            for label in CLASSES:
                print(f"  {label}: {per_class[label]:.2f}%")

            result_row = {
                "configuration": name,
                "test_source": source,
                "accuracy_percent": accuracy
            }
            result_row.update({
                f"{label}_accuracy_percent": per_class[label]
                for label in CLASSES
            })
            results.append(result_row)

            confusion_path = REPORT_DIR / f"{name}_{source}_confusion.csv"
            with open(confusion_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["actual/predicted"] + list(CLASSES))

                for i, label in enumerate(CLASSES):
                    writer.writerow([label, *confusion[i].tolist()])

    summary_path = REPORT_DIR / "classifier_results.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\n===== FINAL CLASSIFICATION SUMMARY =====")
    for row in results:
        print(
            f"{row['configuration']:25s} "
            f"{row['test_source']:8s} "
            f"{row['accuracy_percent']:.2f}%"
        )

    print(f"\nSaved results: {summary_path}")
    print(f"Saved confusion matrices in: {REPORT_DIR}")


# --------------------------------------------------
# Inference on team_11_preview.wav.
#
# This preview has 12 one-second clips separated by
# 0.25-second silent gaps. Only held-out test clips
# are scored; training clips are skipped.
# --------------------------------------------------

def run_preview_inference(wav_path):
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "The soundfile package is required. Install it with: pip install soundfile"
        ) from exc

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Run the classifier normally once to create it."
        )

    model = np.load(MODEL_PATH)
    mean = model["mean"]
    std = model["std"]
    centroids_array = model["centroids"]
    model_classes = [str(x) for x in model["classes"]]
    test_ids = set(int(x) for x in model["test_ids"])

    if model_classes != list(CLASSES):
        raise ValueError(
            f"Model class order {model_classes} does not match {list(CLASSES)}"
        )

    centroids = {
        label: centroids_array[i]
        for i, label in enumerate(model_classes)
    }

    audio, sample_rate = sf.read(str(wav_path), dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if sample_rate != 16000:
        raise ValueError(
            f"Expected 16000 Hz preview audio, got {sample_rate} Hz"
        )

    clip_ids_in_preview = [0, 1, 24, 25, 48, 49, 72, 73, 96, 97, 120, 121]
    clip_samples = 16000
    gap_samples = 4000
    stride = clip_samples + gap_samples

    print("\n===== PREVIEW WAV INFERENCE =====")
    print(f"Audio: {wav_path}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Duration: {len(audio) / sample_rate:.2f} seconds")
    print("Classifier: saved Mission 5 int16 / 16 kHz / filtered laptop model")
    print("Only held-out test clips are evaluated.\n")

    scored = []
    for preview_index, clip_id in enumerate(clip_ids_in_preview):
        start = preview_index * stride
        end = start + clip_samples

        if end > len(audio):
            raise ValueError(
                f"Preview WAV is too short for clip {clip_id}: "
                f"need samples {start}:{end}, file has {len(audio)}"
            )

        if clip_id not in test_ids:
            print(f"Clip {clip_id:3d}: skipped (training-set clip)")
            continue

        clip_audio = audio[start:end]
        frame_features = extract_features(clip_audio, fs=16000)

        if frame_features.ndim != 2 or frame_features.shape[1] != 40:
            raise ValueError(
                f"Unexpected feature shape for clip {clip_id}: "
                f"{frame_features.shape}"
            )

        if len(frame_features) != 49:
            raise ValueError(
                f"Expected 49 feature frames for clip {clip_id}, "
                f"got {len(frame_features)}"
            )

        vector = np.concatenate([
            frame_features.mean(axis=0),
            frame_features.std(axis=0)
        ])

        vector = (vector - mean) / std

        distances = {
            label: float(np.linalg.norm(vector - centroids[label]))
            for label in model_classes
        }
        predicted = min(distances, key=distances.get)
        actual = CLASSES[clip_id // 24]
        correct = predicted == actual

        scored.append(correct)

        print(
            f"Clip {clip_id:3d} | "
            f"actual: {actual:9s} | "
            f"predicted: {predicted:9s} | "
            f"distance: {distances[predicted]:.3f} | "
            f"{'CORRECT' if correct else 'WRONG'}"
        )

    if not scored:
        print("\nNo held-out test clips were present in this preview.")
        return

    accuracy = np.mean(scored) * 100
    print(
        f"\nPreview held-out subset accuracy: "
        f"{sum(scored)}/{len(scored)} = {accuracy:.2f}%"
    )
    print(
        "Note: this preview contains only a small subset of the held-out clips. "
        "It is an inference smoke test, not the official 48-clip test accuracy."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Mission 5 classifier training/evaluation and preview inference"
    )
    parser.add_argument(
        "--infer",
        nargs="?",
        const=str(ROOT / "team_11_preview.wav"),
        help=(
            "Run inference on the preview WAV using the saved model. "
            "If no path is supplied, uses team_11_preview.wav in the project root."
        )
    )

    args = parser.parse_args()

    if args.infer:
        wav_path = Path(args.infer)
        if not wav_path.is_absolute():
            wav_path = (Path.cwd() / wav_path).resolve()
        run_preview_inference(wav_path)
    else:
        run_evaluation()
