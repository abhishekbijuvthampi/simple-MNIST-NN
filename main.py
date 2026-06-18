import numpy as np
import matplotlib.pyplot as plt

def convert_img(img_file):
    with open(img_file, 'rb') as f:
        img_magic = int.from_bytes(f.read(4), 'big')
        no_img = int.from_bytes(f.read(4), 'big')
        img_rows = int.from_bytes(f.read(4), 'big')
        img_cols = int.from_bytes(f.read(4), 'big')

        images = []



        for i in range(no_img):
            image = []

            for j in range(img_rows*img_cols):
                image.append(ord(f.read(1)))

            images.append(image)

    return images

def convert_label(label_file):
    with open(label_file, 'rb') as l:
        label_magic = int.from_bytes(l.read(4), 'big')
        no_label = int.from_bytes(l.read(4), 'big')

        labels = []

        for _ in range(no_label):
            labels.append(ord(l.read(1)))

    return labels

def params():
    W1 = np.random.randn(128, 784) * 0.01
    b1 = np.zeros((128, 1))

    W2 = np.random.randn(10, 128) * 0.01
    b2 = np.zeros((10, 1))

    return W1, b1, W2, b2

def ReLU(z):
    return np.maximum(z, 0)

def softmax(z):
    A = np.exp(z) / sum(np.exp(z))
    return A

def one_hot(y):
    result = np.zeros((len(y), 10))
    result[np.arange(len(y)), y] = 1
    return result.T

def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1.dot(X) + b1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2

def ReLU_deriv(Z):
    return (Z > 0)

def backard_prop(Z1, A1, Z2, A2, W1, W2, X, Y):
    one_hot_y = one_hot(Y)
    dZ2 = A2 - one_hot_y

    m = X.shape[1]
    dW2 = (dZ2.dot(A1.T)) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dA1 = W2.T.dot(dZ2)
    dZ1 = dA1 * ReLU_deriv(Z1)

    dW1 = (dZ1.dot(X.T)) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return dW1, db1, dW2, db2

def update_para(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1 
    
    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2

    return W1, b1, W2, b2

def perdiction(A2):
    pred = np.argmax(A2, axis=0)
    return pred

def accuracy(perdiction, label):
    return np.mean(perdiction == label)

def gradient_descent(X, Y, alpha, epochs):
    W1, b1, W2, b2 = params()
    for epoch in range(epochs):
        Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)
        dW1, db1, dW2, db2 = backard_prop(Z1, A1, Z2, A2, W1, W2, X, Y)
        W1, b1, W2, b2 = update_para(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        
        perds = perdiction(A2)
        accu = accuracy(perds, Y)
        print(
            f"Epoch {epoch+1: 3d}\n"
            f"Accuracy: {accu:.4f}"
        )
    return W1, b1, W2, b2 

def test_predictions(X, Y, W1, b1, W2, b2):
    Z1, A1, Z2, A2 = forward_prop(W1, b1, W2, b2, X)

    perd = perdiction(A2)

    acc = accuracy(perd, Y)

    print(f"\nTest Accuracy: {acc:.4f}")

    return perd, acc

def img_prediction(index, X, Y, W1, b1, W2, b2):
    
    img = X[:, index: index+1]

    _, _, _, A2 = forward_prop(W1, b1, W2, b2, img)

    pred = perdiction(A2)[0]

    plt.imshow(img.reshape(28,28), cmap= "gray")
    plt.title(f"Prediction: {pred} | Actual: {Y[index]}")
    plt.show()




img_train = convert_img('Data/Train/train_img.idx3-ubyte')
label_train= convert_label('Data/Train/train_label.idx1-ubyte')

img_train = (np.array(img_train, dtype=np.float32).reshape(-1, 784) / 255).T
label_train = np.array(label_train)

img_test = convert_img('Data/Test/test_img.idx3-ubyte')
label_test= convert_label('Data/Test/test_label.idx1-ubyte')

img_test = (np.array(img_test, dtype=np.float32).reshape(-1, 784) / 255).T
label_test = np.array(label_test)

W1, b1, W2, b2 = gradient_descent(img_train, label_train, 0.1, 250)

predictions, accuracys = test_predictions(img_test, label_test, W1, b1, W2, b2)

img_prediction(np.random.randint(0, 10000), img_test, label_test, W1, b1, W2, b2)