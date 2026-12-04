# fashion-cnn

A small convolutional neural network (CNN) in PyTorch that classifies 28x28 grayscale images of clothes from the Fashion-MNIST dataset into 10 classes.

## Results

Trained for 10 epochs on CPU (Adam, learning rate 0.001, batch size 64).

| Metric | Value |
| --- | --- |
| Training accuracy | 94.1% |
| Test accuracy | 92.4% |
| Test loss | 0.220 |

Accuracy per class on the test set:

| Class | Accuracy |
| --- | --- |
| Trouser | 0.986 |
| Sneaker | 0.985 |
| Bag | 0.983 |
| Sandal | 0.977 |
| Ankle boot | 0.954 |
| Dress | 0.947 |
| Coat | 0.912 |
| T-shirt | 0.899 |
| Pullover | 0.885 |
| Shirt | 0.710 |

Shirt is the hardest class: the network often confuses it with T-shirt, Pullover and Coat, which look very similar at 28x28 pixels.

### Charts

Training history (loss and accuracy per epoch):

![Training history](charts/training_history.png)

Confusion matrix on the test set:

![Confusion matrix](charts/confusion_matrix.png)

Predictions on the first test images (green = correct, red = wrong):

![Predictions](charts/predictions.png)

## Experiment: 5 vs 10 epochs

| Epochs | Train accuracy | Test accuracy | Test loss |
| --- | --- | --- | --- |
| 5 | 91.4% | 91.4% | 0.244 |
| 10 | 94.1% | 92.4% | 0.220 |

With 5 epochs train and test accuracy are equal. With 10 epochs the test accuracy is 1 point higher, but the gap between train and test grows (94.1% vs 92.4%) and the test loss fluctuates between epochs while the training loss keeps falling. This is an early sign of overfitting: the network starts to memorize the training images.

## How it works

The network has two parts:

1. Feature extractor: two blocks of `Conv2d` + `ReLU` + `MaxPool2d`. The convolutions look for simple patterns (edges, corners, textures), and pooling halves the image size, so the second block finds more complex shapes.
2. Classifier: the feature maps are flattened and passed through a `Linear` layer with `ReLU` and `Dropout(0.3)`, then a final `Linear` layer gives 10 scores, one per class.

Training loop for every batch: reset gradients (`zero_grad`), compute the loss with `CrossEntropyLoss`, compute gradients (`backward`), update the weights with Adam (`step`). After every epoch the model is evaluated on the 10,000 test images.

## Installation

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage

```
python train.py
```

The first run downloads the dataset (about 30 MB) into `data/`. The script prints metrics for every epoch and per-class accuracy, saves the trained weights to `models/fashion_cnn.pt` and the charts to `charts/`. The number of epochs is set by `EPOCHS` at the top of `train.py`.

## Limitations

- The model is intentionally small, so there is room for improvement (data augmentation, a deeper network, early stopping).
- Fashion-MNIST images are small and clean, so the accuracy here is higher than it would be on real photos of clothes.
- The test set is also used to monitor training after each epoch; a separate validation set would be cleaner.

## Technologies

Python, PyTorch, torchvision, NumPy, Matplotlib