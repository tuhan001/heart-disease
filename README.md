# Heart Disease Prediction API

A small FastAPI service that uses a trained Random Forest classifier to predict
the presence of heart disease. This is an educational deployment example, not a
medical diagnostic tool.

## Project files

- `app/`: API and Pydantic request schema
- `model/heart_model.joblib`: trained classifier
- `data/heart.csv`: Heart Disease dataset
- `training/train.py`: script to train and save the classifier
- `Dockerfile` and `docker-compose.yml`: container configuration

## Run locally with Python

Use Python 3.11 or newer:

```shell
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open the interactive API docs at <http://localhost:8000/docs>.

## Train the model

The included dataset is used by default:

```shell
python training/train.py
```

To train from another CSV file with the same feature columns and a binary
`target` column:

```shell
python training/train.py --csv path/to/heart.csv
```

The trained model is written to `model/heart_model.joblib`.

## Run with Docker Compose

From the project root:

```shell
docker-compose build
docker-compose up
```

Then open <http://localhost:8000/docs>. Stop the service with `Ctrl+C`.

## API

- `GET /health` reports whether the API and model are available.
- `GET /info` returns the classifier type and expected feature names.
- `POST /predict` accepts all 13 model features and returns a boolean
  `heart_disease` result, the numeric prediction, and its estimated probability.

Example request:

```shell
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"age\":52,\"sex\":1,\"cp\":0,\"trestbps\":125,\"chol\":212,\"fbs\":0,\"restecg\":1,\"thalach\":168,\"exang\":0,\"oldpeak\":1.0,\"slope\":2,\"ca\":2,\"thal\":3}"
```

## Deploy to Render

1. Push the project to a GitHub repository.
2. In Render, create a **New Web Service** and connect that repository.
3. Select **Docker** as the runtime and use the repository root as the build
   context (the `Dockerfile` is in the root).
4. Deploy. The container listens on the `PORT` environment variable provided by
   Render.
5. Test `https://<your-service>.onrender.com/health`, `/info`, and `/docs`.

## Disclaimer

Predictions are for educational purposes only and must not be used for medical
decisions."# heart-disease" 
"# heart-disease" 
