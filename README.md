# Surface Roughness Classification

Classifies microscope images of machined metal surfaces into 16 roughness levels. It compares a small CNN trained from scratch with a pre-trained MobileNetV2.

Course project for ME228, IIT Bombay, by Preyash Shah.

## Results

Measured on 768 validation images (48 per level):

| Model | Accuracy | Within one level | Macro F1 |
|---|---|---|---|
| Custom CNN (3 conv blocks) | 78% | 97% | 0.77 |
| MobileNetV2, frozen ImageNet base | **81%** | 96% | **0.81** |

Most mistakes land on the neighbouring level. The hardest pair for both models is `42` and `45`.

![Confusion matrix for MobileNetV2](figures/confusion_mobilenetv2.png)

More plots: [custom CNN confusion matrix](figures/confusion_custom_cnn.png), [learning curves](figures/learning_curves.png).

## Known limits

1. **The accuracy is probably too high for new parts.** The dataset cuts 40 crops from each high-resolution photo, and this project split the crops at random. Crops from the same photo end up in both training and validation. A fair test would split by source photo.
2. **There is no separate test set.** The validation images were also used for early stopping.
3. **The hyperparameter comparison is not valid.** Runs B (dropout 0.7) and C (learning rate 0.0001) stopped after 5 epochs while still improving, because all runs shared one Keras `EarlyStopping` object that keeps its best score between runs. Only Run A trained fully. The fix is to create a new callback for each run.
4. **One run per model.** There is no estimate of run-to-run variation, so the 3-point gap may not hold.

## Method

- **Data:** 3,840 images at 100x magnification, 240 per level, split 80/20 with equal shares of each level.
- **Input:** 128 x 128 RGB, scaled to 0-1, with random horizontal and vertical flips in training.
- **Custom CNN:** 32, 64 and 128 filters with max pooling, then a 128-unit layer with dropout 0.5. Trained for 20 epochs.
- **MobileNetV2:** ImageNet weights, frozen, with a new 128-unit head. Stopped after 16 epochs.

## Run it

Open `surface_roughness_classification.ipynb` in Google Colab, or locally:

```bash
pip install -r requirements.txt
jupyter notebook surface_roughness_classification.ipynb
```

The first code cell downloads the dataset (263 MB) from Kaggle. On a CPU, the custom CNN takes about a minute per epoch.

The saved outputs are from the original run. Figures that showed dataset images were removed because of the dataset licence.

## Dataset

[Surface Roughness Classification](https://www.kaggle.com/datasets/sahini/surface-roughness-classification) on Kaggle: electro-discharge machined surfaces, licensed CC BY-NC-ND 4.0. The images are not included here. Its authors ask users to cite:

> Anagun, Y., Isik, S. and Cakir, F.H. "Surface Roughness Classification of Electro Discharge Machined Surfaces with Deep Ensemble Learning." *Measurement* (2023): 112855. doi: 10.1016/j.measurement.2023.112855
