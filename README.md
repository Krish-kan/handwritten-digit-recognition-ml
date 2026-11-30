# Handwritten Digit Recognition with Machine Learning

An educational Python project that compares classical machine-learning classifiers and a convolutional neural network (CNN) on the MNIST handwritten-digits dataset.

## Models

- K-Nearest Neighbors (KNN)
- Logistic Regression
- Support Vector Classifier (SVC)
- Decision Tree
- Convolutional Neural Network (CNN)

The classical models use flattened, scaled image features. The CNN uses the original 28 × 28 grayscale image shape.

## Tech stack

Python, TensorFlow/Keras, scikit-learn, NumPy and Pandas.

## Repository structure

```text
.
├── dataset/
│   └── README.md
├── src/
│   ├── cnn_model.py
│   ├── data_preprocessing.py
│   ├── evaluate_models.py
│   └── train_models.py
└── requirements.txt
```

## Setup

Use Python 3.10 or a compatible version supported by the installed TensorFlow release.

```bash
git clone https://github.com/Krish-kan/handwritten-digit-recognition-ml.git
cd handwritten-digit-recognition-ml

python -m venv .venv
```

Activate the virtual environment:

- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The MNIST dataset is loaded through `tensorflow.keras.datasets`; it is downloaded by Keras on first use. No separate dataset download is required.

## Run the classical models

The project modules are currently written as scripts within `src/`. Run the following from the repository root:

```bash
cd src
python -c "from data_preprocessing import load_and_preprocess_data; from train_models import train_models; from evaluate_models import evaluate_models; x_train, x_test, y_train, y_test = load_and_preprocess_data(); models = train_models(x_train, y_train); evaluate_models(models, x_test, y_test)"
```

This trains KNN, Logistic Regression, SVC and Decision Tree models and prints their test accuracy. Training time depends on your hardware.

## Run the CNN

From the repository root:

```bash
cd src
python -c "from cnn_model import train_cnn; train_cnn()"
```

The CNN training function trains for five epochs, evaluates on the MNIST test split and prints the test accuracy.

## Notes

- This repository is an educational project, not a production-ready recognition service.
- Accuracy and runtime depend on the software versions and hardware used. No benchmark values are claimed here.
- The MNIST dataset is distributed separately from this repository. Review the dataset provider's terms before redistributing dataset copies.

## Contributing

Bug reports, documentation improvements, reproducibility fixes and well-tested model enhancements are welcome. Please describe the change and how you tested it when opening a pull request.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
