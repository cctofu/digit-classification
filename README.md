# MNIST Digit Classification with MLP

This project implements a **Multi-Layer Perceptron (MLP)** to classify handwritten digits from the MNIST dataset. The work explores the impact of different **activation functions (SELU, Swish, GELU)** and **loss functions (MSE, CrossEntropy, Hinge)** on model performance, convergence, and computational efficiency.

---

## 📦 Environment

- **Python**: 3.9.6  
- **NumPy**: 1.23.5  
- **Hardware**: MacBook Pro (Apple M1 chip)  

---

## ⚙️ Base Configuration

| Parameter       | Value   |
|-----------------|---------|
| learning_rate   | 0.1 (modified to 0.01 for some configs) |
| weight_decay    | 0.0001 |
| momentum        | 0.9 |
| batch_size      | 100 |
| max_epoch       | 100 |
| disp_freq       | 50 |
| test_epoch      | 5 |

---

## 🧠 Network Architectures

### Single Hidden Layer
```python
model = Network()
model.add(Linear('fc1', 784, 128, 0.01))
model.add(Activation())
model.add(Linear('fc2', 128, 10, 0.01))
```
### Double Hidden Layer
```python
model = Network()
model.add(Linear('fc1', 784, 256, 0.01))
model.add(Activation())
model.add(Linear('fc2', 256, 128, 0.01))
model.add(Activation())
model.add(Linear('fc3', 128, 10, 0.01))
```
