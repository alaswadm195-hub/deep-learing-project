# Age Estimation and Gender Classification

A five-person computer vision project using one **ResNet50** backbone for two image prediction tasks. A regression head estimates age in years, while a classification head predicts one of two gender labels supplied by the dataset.

[Model](model.py) · [Data preparation](preprocessing.py) · [Training](train.py) · [Evaluation](test.py) · [Inference API](app.py)

## How it works

| Stage | Implementation |
| --- | --- |
| Prepare images | MTCNN face detection, OpenCV and Albumentations |
| Extract features | Shared ResNet50 backbone with optional pretrained weights |
| Estimate age | Regression head trained with L1 loss |
| Predict a dataset label | Two-class head trained with cross-entropy |
| Optimize | AdamW with a learning-rate scheduler |
| Evaluate | Mean absolute error in years, classification accuracy and a confusion matrix |

## Run locally

Use a virtual environment with PyTorch and torchvision builds compatible with your platform. Review the pinned dependencies in [requirements.txt](requirements.txt) before installing. The source code alone is insufficient for inference. You need a compatible trained checkpoint.

```bash
python -m venv .venv
# Activate the environment for your shell, then install the dependencies
python -m pip install -r requirements.txt
```

### Train and evaluate

Prepare a dataset you have permission to use. The training script reads `processed_data/metadata.csv` with the columns `image_path`, `age`, `gender` and `split`. Use paths accessible from the repository root, numeric ages, class indices 0 or 1, and split names `train`, `val` and `test`. See [preprocessing.py](preprocessing.py) for the data preparation utilities.

```bash
python train.py
python -c "from pathlib import Path; Path('results').mkdir(exist_ok=True)"
python test.py
```

Training writes the best weights to `checkpoints/best_model.pth`. Evaluation loads those weights and writes individual predictions to `results/test_predictions.csv`. Keep image paths and individual predictions private. Report aggregate metrics with the dataset and split used.

### Try inference

With a trusted checkpoint at the path above, run `python app.py` and open [the local API docs](http://127.0.0.1:8000/docs). The endpoint accepts a multipart image in the `file` field.

```bash
curl -F "file=@sample.jpg" http://127.0.0.1:8000/predict
```

The response includes `age`, `gender` and `confidence`. Confidence refers to the classification output only. The endpoint transforms the supplied image directly, so use a cropped face comparable to the training inputs.

## Scope and limitations

This is an academic team project. A prediction reflects patterns in the training labels and cannot establish someone's identity, gender or legal age. Lighting, framing and dataset representation can affect performance. Use consented images and keep the demo local.
