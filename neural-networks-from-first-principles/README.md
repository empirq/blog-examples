# Neural Networks from First Principles — single-neuron classifier

Companion code for the post:
**[Neural Networks from First Principles](https://empirq.com/sarithkhlot/neural-networks-from-first-principles)**

A single neuron (logistic regression) that learns to predict pass/fail from
study hours, built from scratch with NumPy. It exercises the five pieces the
post walks through:

1. **Data** — study hours and their pass/fail labels
2. **Weights & biases** — the tunable parameters
3. **Activation** — the sigmoid function
4. **Loss** — binary cross-entropy
5. **Learning** — backpropagation and gradient descent

## Requirements

- Python 3.8+
- NumPy

```bash
pip install numpy
```

## Run

```bash
python neuron_classifier.py
```

## Expected output

```
Epoch 0, Loss: 0.5385
Epoch 500, Loss: 0.1907
Epoch 1000, Loss: 0.1317
Epoch 1500, Loss: 0.1044
Epoch 2000, Loss: 0.0877
Epoch 2500, Loss: 0.0761
Epoch 3000, Loss: 0.0674
Epoch 3500, Loss: 0.0606
Epoch 4000, Loss: 0.0551
Epoch 4500, Loss: 0.0505

Final weight: [[4.24834391]]
Final bias: [[-10.41946338]]

Predictions:
1.5 study hours → pass probability: 0.0172
2.5 study hours → pass probability: 0.5502
3.5 study hours → pass probability: 0.9885
6.0 study hours → pass probability: 1.0000
```

(`np.random.seed(42)` makes the run reproducible, so you should see these exact numbers.)
