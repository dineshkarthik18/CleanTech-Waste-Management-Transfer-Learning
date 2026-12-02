---
title: CleanTech — Waste, understood
emoji: ♻️
colorFrom: green
colorTo: lime
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# CleanTech: Transfer Learning for Waste Management

CleanTech is an image-classification learning project exploring whether transfer learning can help identify common waste materials. This repository includes the training notebook, project report, and demo recordings.

> **Model status: not included.** There is no trained model export in this repository, so the public demo starts with image upload and classification disabled. It does not show sample predictions, estimated accuracy, or fabricated results.

## What is here

- `app.py` — responsive Gradio Spaces interface and model-aware inference path.
- `cleantech_Transforming_Waste_Management_With_Transfer_Learning.ipynb` — notebook workflow using EfficientNetV2B2 and six material classes.
- `project report/` and `project report.pdf` — project report copies.
- `Video Demo/` — project demo recordings.

## Dataset reference

The project dataset contains 2,527 images across six categories. The counts below are the verified reference counts supplied for this project; they describe the dataset only, not model predictions or performance.

| Category | Images |
| --- | ---: |
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |
| **Total** | **2,527** |

The dataset archive is not included. The notebook refers to the [Trash Type Image Dataset](https://www.kaggle.com/datasets/farzadnekouei/trash-type-image-dataset/code); obtain it from its source and follow its terms if you intend to reproduce training.

## Run locally

Use Python 3.10 or 3.11, then install the app dependencies and launch Gradio:

```bash
python -m pip install -r requirements.txt
python app.py
```

With no trained model present, the app still launches but explicitly keeps image classification disabled.

## Enable inference with real trained weights

The notebook currently saves a whole Keras model as `Effiicientnetv2b2.keras` in its working directory. To enable inference in this app:

1. Train and evaluate the model using the notebook and the appropriate dataset.
2. Save or rename the **whole model** in native Keras `.keras` format to exactly:

   ```text
   models/cleantech_efficientnetv2b2.keras
   ```

3. Keep the model's six output scores in this order: `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`. It must accept one `124 × 124 × 3` RGB image and return six softmax probabilities.
4. Ensure the export is compatible with the TensorFlow/Keras version in `requirements.txt`, then restart the app. It checks the input and output shapes before enabling the upload and classify controls.

For Hugging Face Spaces, create a **Gradio** Space from this repository and include the model file at that exact path in the Space repository (large model files may be stored with Git LFS). Do not upload the dataset archive as part of this app setup. Confirm that the Space hardware has enough memory for TensorFlow and the exported model. Without that real model artifact, the expected state is “Classifier not available.”

The app's image conversion follows the notebook's 124 × 124 RGB model input. The original notebook applies EfficientNetV2 preprocessing; its backbone is configured with built-in preprocessing. No inference results are available until trained weights are supplied.

## Project resources

- [Training notebook](cleantech_Transforming_Waste_Management_With_Transfer_Learning.ipynb)
- [Project report PDF](project%20report/project%20report.pdf)
- [Demo recordings](Video%20Demo/)
- Dataset source: [Trash Type Image Dataset](https://www.kaggle.com/datasets/farzadnekouei/trash-type-image-dataset/code)
