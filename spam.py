import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "SMSSpamCollection"
MODEL_PATH = PROJECT_DIR / "spam_model.joblib"
METRICS_PATH = PROJECT_DIR / "model_metrics.json"
RANDOM_STATE = 42


def load_data(data_path: Path = DATA_PATH):
    labels = []
    messages = []

    with data_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                label, message = line.split("\t", 1)
            except ValueError as error:
                raise ValueError(
                    f"Invalid row at line {line_number}: expected TAB-separated label and message"
                ) from error
            if label not in {"ham", "spam"}:
                raise ValueError(f"Invalid label '{label}' at line {line_number}")
            labels.append(label)
            messages.append(message)

    if not messages:
        raise ValueError(f"No messages found in {data_path}")
    return messages, labels


def make_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    sublinear_tf=True,
                    min_df=2,
                    ngram_range=(1, 2),
                ),
            ),
            ("classifier", classifier),
        ]
    )


def candidate_models():
    return {
        "logistic_regression": make_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            )
        ),
        "multinomial_naive_bayes": make_pipeline(
            MultinomialNB(alpha=0.2)
        ),
        "linear_svm": make_pipeline(
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
    }


def train(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH,
          metrics_path: Path = METRICS_PATH):
    messages, labels = load_data(data_path)
    train_messages, test_messages, train_labels, test_labels = train_test_split(
        messages,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    comparison = {}
    fitted_models = {}
    for name, model in candidate_models().items():
        scores = cross_val_score(
            model,
            train_messages,
            train_labels,
            cv=5,
            scoring="f1_macro",
            n_jobs=-1,
        )
        comparison[name] = {
            "cross_validation_f1_macro_mean": float(scores.mean()),
            "cross_validation_f1_macro_std": float(scores.std()),
        }
        model.fit(train_messages, train_labels)
        fitted_models[name] = model

    best_name = max(
        comparison,
        key=lambda name: comparison[name]["cross_validation_f1_macro_mean"],
    )
    best_model = fitted_models[best_name]
    predictions = best_model.predict(test_messages)

    report = classification_report(
        test_labels,
        predictions,
        labels=["ham", "spam"],
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "dataset": {
            "total_messages": len(messages),
            "train_messages": len(train_messages),
            "test_messages": len(test_messages),
            "spam_messages": labels.count("spam"),
            "ham_messages": labels.count("ham"),
        },
        "model_comparison": comparison,
        "selected_model": best_name,
        "test_accuracy": float(accuracy_score(test_labels, predictions)),
        "test_f1_macro": float(f1_score(test_labels, predictions, average="macro")),
        "test_f1_spam": float(f1_score(test_labels, predictions, pos_label="spam")),
        "classification_report": report,
        "confusion_matrix": {
            "labels": ["ham", "spam"],
            "values": confusion_matrix(
                test_labels, predictions, labels=["ham", "spam"]
            ).tolist(),
        },
    }

    joblib.dump(best_model, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    return best_model, metrics


def load_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run 'python spam.py train' first."
        )
    return joblib.load(model_path)


def predict(messages, model_path: Path = MODEL_PATH):
    model = load_model(model_path)
    normalized = [message.strip() for message in messages]
    if not normalized or any(not message for message in normalized):
        raise ValueError("Messages must be non-empty")

    predictions = model.predict(normalized)
    probabilities = (
        model.predict_proba(normalized)[:, list(model.classes_).index("spam")]
        if hasattr(model, "predict_proba")
        else None
    )

    results = []
    for index, message in enumerate(normalized):
        result = {"message": message, "prediction": str(predictions[index])}
        if probabilities is not None:
            result["spam_probability"] = round(float(probabilities[index]), 6)
        results.append(result)
    return results


def build_parser():
    parser = argparse.ArgumentParser(description="Train or use the SMS spam detector")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate the model")
    train_parser.add_argument("--data", type=Path, default=DATA_PATH)
    train_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    train_parser.add_argument("--metrics", type=Path, default=METRICS_PATH)

    predict_parser = subparsers.add_parser(
        "predict", help="Classify one or more SMS messages"
    )
    predict_parser.add_argument("messages", nargs="+")
    predict_parser.add_argument("--model", type=Path, default=MODEL_PATH)
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "train":
        train(args.data, args.model, args.metrics)
    else:
        for result in predict(args.messages, args.model):
            print(json.dumps(result))


if __name__ == "__main__":
    main()
