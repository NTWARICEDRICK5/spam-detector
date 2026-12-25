import tempfile
import unittest
from pathlib import Path

import spam


class SpamDetectorTests(unittest.TestCase):
    def test_load_data(self):
        messages, labels = spam.load_data()
        self.assertEqual(len(messages), 5574)
        self.assertEqual(labels.count("spam"), 747)
        self.assertEqual(labels.count("ham"), 4827)

    def test_predict_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            metrics_path = Path(directory) / "metrics.json"
            spam.train(spam.DATA_PATH, model_path, metrics_path)

            results = spam.predict(
                [
                    "Congratulations! Call now to claim your free cash prize.",
                    "Are we still meeting for lunch tomorrow?",
                ],
                model_path,
            )

            self.assertEqual(results[0]["prediction"], "spam")
            self.assertEqual(results[1]["prediction"], "ham")


if __name__ == "__main__":
    unittest.main()
