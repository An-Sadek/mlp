import numpy as np


def relu(X):
    return np.maximum(0, X)
    
def sigmoid(X):
    return 1/(1 + np.e**(-X))
    

if __name__ == "__main__":
    arr = np.array([-500, 0, 500])

    relu_arr = relu(arr)
    print(relu_arr)

    s_arr = sigmoid(arr)
    print(s_arr)
    
