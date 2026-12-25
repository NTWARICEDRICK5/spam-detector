# SMS Spam Detector

[![Tests](https://github.com/NTWARICEDRICK5/spam-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/NTWARICEDRICK5/spam-detector/actions/workflows/tests.yml)

Classifies SMS messages as `spam` or `ham` (not spam) with scikit-learn. You can use it from the command line, through a FastAPI endpoint, on a simple web page, or in Docker.

## How it works

1. **TF-IDF** turns each message into numbers based on its words and word pairs.
2. Three models are compared with 5-fold cross-validation on the training data: logistic regression, multinomial Naive Bayes and linear SVM.
3. The best one (by macro F1) is evaluated on messages it has not seen (20% of the data).
4. It is saved as `spam_model.joblib`.

## Project files

| File | Purpose |
|---|---|
| `spam.py` | Loads data, trains, evaluates and predicts |
| `app.py` | FastAPI app: web page and `/predict` endpoint |
| `index.html` | Web page |
| `test_spam.py` | Model tests |
| `test_app.py` | API tests |
| `Dockerfile` | Builds the Docker image |
| `.dockerignore` | Files kept out of the Docker build |
| `.github/workflows/tests.yml` | Runs the tests on GitHub |
| `requirements.txt` | Python libraries |
| `model_metrics.json` | Results of a training run |

## Setup

Tested with Python 3.12 on Ubuntu. Run all commands from the project folder.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Get the data

The dataset is not included in this repository.

```bash
wget -O sms.zip "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
unzip sms.zip
```

## Usage

Train the model first:

```bash
python3 spam.py train
```

Predict from the command line:

```bash
python3 spam.py predict "Congratulations, claim your free cash prize"
```

Start the web app:

```bash
uvicorn app:app --reload
```

- Web page: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/docs

`--reload` is for development only.

## Run with Docker

Train the model first, because it is copied into the image. Then:

```bash
docker build -t spam-detector .
docker run --rm -p 127.0.0.1:8000:8000 spam-detector
```

Open http://127.0.0.1:8000/ and press Ctrl+C to stop. Rebuild the image after changing the code, page or model.

## API

`POST /predict`

```json
{"message": "Are we still meeting for lunch today?"}
```

Response:

```json
{"message": "Are we still meeting for lunch today?", "prediction": "ham"}
```

Surrounding spaces are removed. The message must then have 1 to 1000 characters, otherwise the API returns `422`.

## Tests

```bash
python3 -m unittest -v
```

The tests need the dataset and a trained model.

GitHub Actions runs them on every push and pull request: it installs the libraries, downloads the data, trains the model, then runs the tests.

## Results

Linear SVM, on 1115 test messages:

| Measure | Result |
|---|---|
| Accuracy | 99.0% |
| Spam caught | 141 of 149 |
| Normal messages wrongly flagged | 3 of 966 |

## Limitations

- The data is older, English SMS. Newer scam styles can slip through: "Hi, your parcel is waiting. Please confirm your details today." is a likely example.
- Other languages are not supported.
- A high test score does not guarantee the same result on today's messages.

## Security

Only load a `.joblib` model that you trained yourself. Loading an untrusted one can run malicious code.

## Dataset credit

[SMS Spam Collection v.1](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) by Tiago A. Almeida and José María Gómez Hidalgo: 5574 messages (4827 ham, 747 spam). See the `readme` file in the download for its terms.

> Almeida, T.A., Gómez Hidalgo, J.M., Yamakami, A. *Contributions to the Study of SMS Spam Filtering: New Collection and Results.* ACM DocEng, 2011.