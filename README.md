# Age Estimation from Photos

[![checks](https://github.com/N4D3RI/age-verification-cnn/actions/workflows/ci.yml/badge.svg)](https://github.com/N4D3RI/age-verification-cnn/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

Estimates a person's age from a photo, to find out whether a camera could help a store stop selling alcohol to minors.

![Overview](docs/overview.png)

## The answer

As a helper, yes. As the judge, no.

At its best epoch the model is off by 6.6 years on average. That sounds close until you apply it to a cutoff at 21: a 19 year old can read as 25.

So the version that works is triage. If someone clearly looks over 30, let the sale go through. If they are anywhere near the line, ask for ID. When the model is wrong, the usual cost is one extra ID check.

## How it works

A ResNet50 pretrained on ImageNet, fine tuned on 7,591 labeled faces, with a single output: age.

| | Average error |
| --- | --- |
| Best epoch, 17 of 20 | 6.64 years |
| Final epoch | 7.65 years |
| Training faces | 3.18 years |

The gap between training faces and new ones is overfitting. The script now uses early stopping and keeps the best epoch, so the saved model is the epoch 17 version, not the final one. The numbers above are from the run before I added it.

## Run it

```bash
git clone https://github.com/N4D3RI/age-verification-cnn.git
cd age-verification-cnn
pip install -r requirements.txt

export FACES_PATH=/path/to/faces/
python explore_faces.py     # data overview, runs on CPU
python train_age_model.py   # needs a GPU, about 12 minutes
```

## Limits

Only 6.9 percent of the photos show people over 60, so one average hides weaker results there. Anything using real cameras would also need a privacy review first. Faces are biometric data.

[Full writeup](docs/WRITEUP.md) covers the data, the training run and the deployment case.

**Stack:** TensorFlow, Keras

**Data:** [ChaLearn Looking at People APPA-REAL](https://chalearnlap.cvc.uab.cat/dataset/26/description/), under its own terms and not included here. The scripts expect a folder with labels.csv (file_name, real_age) and the images in final_files/. Code is [MIT](LICENSE).
