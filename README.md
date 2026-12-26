# Handwritten Digit Recognition from Scratch



A neural network that recognises handwritten digits, built using only NumPy. It's based on 3Blue1Brown's [neural network series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi). My goal was to implement every part myself, including the forward pass, backpropagation and gradient descent, instead of relying on a deep learning framework.



**Test accuracy: 94.5%** on the 10,000 MNIST test images.





## Overview



The network follows the same structure as the one in the videos:



| Layer | Neurons | Role |
|---|---|---|
| Input | 784 | One per pixel of a 28×28 image |
| Hidden 1 | 16 | Sigmoid activation |
| Hidden 2 | 16 | Sigmoid activation |
| Output | 10 | Softmax: one probability per digit |



That gives 13,002 trainable parameters in total, 12,960 weights and 42 biases. This matches the "about 13,000" mentioned in the first video.



## From theory to implementation



The videos explain the ideas visually. Writing them as code is what made each concept concrete for me.



- **Forward pass (Chapter 1).** Each layer computes a weighted sum of the previous layer, adds a bias and applies an activation function. Using matrix multiplication, a whole batch of images goes through each layer in a single operation.

- **Gradient descent (Chapter 2).** The network trains on mini-batches of 32 images. After each batch, every weight moves a small step in the direction that reduces the error. Ten passes over the 60,000 training images add up to 18,750 updates.

- **Backpropagation (Chapters 3 and 4).** The error is computed at the output and passed backwards through the network, one layer at a time. Each weight's gradient depends on two things: how active the neuron feeding into it was, and the slope of the activation function (the chain rule). This was the most involved part to implement, and the most rewarding to get working.



## Design choices



Two changes from the videos improved training:



- **Softmax with cross-entropy loss** instead of mean squared error. The outputs become proper probabilities, and the output-layer gradient simplifies to *prediction − target*, which trains faster and more reliably.

- **Xavier initialisation.** The weights are scaled by √(1/n), where n is the number of inputs to the layer. With unscaled random weights, the first layer's sums (over 784 inputs) are large enough to saturate the sigmoid, and the gradients nearly vanish.



**Hyperparameters:** learning rate 0.5, batch size 32, 10 epochs.


## Results



**Per-digit performance:** the hardest digits was 5 and the easiest was 1.



**Where it goes wrong:** most mistakes happen on digits that are genuinely ambiguous. In the sample above, the network misread:

- a thin 9 as a 1, with 76% confidence

- an open 6 as a 5, with 71% confidence

- a looped 2 as a 3, with 71% confidence



Its confidence is also noticeably lower on unusual handwriting, even when it's right. For example, it was only 60% confident on a heavily slanted 5.



## Debugging notes



A few bugs came up during development that taught me how to read NumPy errors:



- **A shape mismatch, `(70000,10)` vs `(16,)`.** This had two causes:

&#x20; - The output layer used the second hidden layer's biases (`b[1]`, which has 16 values) instead of its own (`b[2]`, which has 10).

&#x20; - The function parameter was named `x`, but the body referenced `X`, so it silently used the full 70,000-image dataset instead of the batch passed in.

- **`cannot unpack non-iterable NoneType object`.** A missing `return` statement in `forward()`.



The main takeaway: when an error shows an unexpected dimension, trace where that number came from.



## Limitations and next steps



- **Sensitive to position.** A fully connected network learns which specific pixels activate for each digit. If a digit is shifted or drawn in an unusual style, it activates different pixels and accuracy drops.

- **Next steps:**

&#x20; - Test the network on my own handwritten digits.

&#x20; - Rebuild the classifier as a convolutional neural network (CNN) in PyTorch. A CNN detects features regardless of where they appear in the image. Then compare the two on accuracy, code complexity and robustness.



## Running the project



```bash

pip install numpy scikit-learn matplotlib

jupyter notebook mnist_from_scratch.ipynb

```



The MNIST dataset (about 50 MB) downloads automatically through scikit-learn on the first run.

## Sample Prediction
![Sample Prediction:](pred.png)


## Example of a prediction error


![Error when trying to detect 5:](error.png)


## Acknowledgements



- [3Blue1Brown, Neural Networks series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)

- [MNIST database](https://en.wikipedia.org/wiki/MNIST_database), by Yann LeCun, Corinna Cortes and Christopher J.C. Burges

