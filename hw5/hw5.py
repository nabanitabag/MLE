import sys
import math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

#########################################
NUM_ITERS = 200 ####Do not edit this!####
#########################################

if __name__ == "__main__":
    #Read in inputs
    filename = sys.argv[1]
    df = pd.read_csv(filename)

    #Question 1 - Visualize Data
    plt.figure(figsize=(10, 6))
    plt.plot(df['year'], df['days'], 'b-', linewidth=2, marker='o', markersize=4)
    plt.xlabel('Year')
    plt.ylabel('Number of Frozen Days')
    plt.grid(True, alpha=0.3)
    plt.savefig("data_plot.jpg")

    #Question 2 - Data Normalization
    X = df['year'].values 
    Y = df['days'].values 
    
    m = np.min(X)  
    M = np.max(X) 
    X_normalized = (X - m) / (M - m)
    
    # with bias column
    # X̃ = [x̃1, 1; x̃2, 1; ...; x̃n, 1]
    X_augmented = np.column_stack([X_normalized, np.ones(len(X_normalized))])
    print("Q2:")
    print(X_augmented)

    #Question 3 - Linear Regression w/ Closed Form Solution
    # Closed-form solution: [w, b] = (X̃^T X̃)^(-1) X̃^T Y
    
    XTX = np.dot(X_augmented.T, X_augmented)
    XTX_inv = np.linalg.inv(XTX)
    
    XTY = np.dot(X_augmented.T, Y)

    weights = np.dot(XTX_inv, XTY)

    print("Q3:")
    print(weights)
    
    #Question 4 - Linear Regression w/ Gradient Descent
    
    LEARNING_RATE = 0.7 #IMPORTANT: You will tune this so that the gradient descent converges
    
    gd_X = torch.tensor(X_augmented)
    gd_Y = torch.tensor(Y)
    gd_weights = torch.zeros(2, dtype=torch.float64, requires_grad=True)

    n = len(gd_Y)
    losses = np.zeros(NUM_ITERS)
    
    print("Q4a:")
    for iter in range(NUM_ITERS):
        # y_hat = X * weights (matrix multiplication)
        y_hat = torch.matmul(gd_X, gd_weights)
        
        # Compute MSE loss: (1/n) * sum((y_hat - y)^2)
        loss = torch.mean((y_hat - gd_Y) ** 2)
        
        losses[iter] = loss.item()
        
        #Prints the weight and bias every 20 iterations
        if iter % 20 == 0:            
            print(gd_weights.detach().numpy())
        
        #Performs a backward pass through the computation graph
        #After this line, the gradient of the loss with respect to the weights is in gd_weights.grad
        loss.backward()

        #Performs one step of gradient descent
        with torch.no_grad():
            gd_weights -= LEARNING_RATE * gd_weights.grad

        #Resets the computation graph
        gd_weights.grad.zero_()

    plt.figure()
    plt.plot(range(NUM_ITERS), losses)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.savefig("loss_plot.jpg")

    print("Q4b:", LEARNING_RATE)
    print("Q4c: I began with a learning rate of 0.1 and observed that although gradient descent converged, the final weights were not sufficiently close to the closed-form solution. Increasing the learning rate to 0.5 led to better convergence, with differences of about 0.0003 for the weight and 0.0002 for the bias—both well within the 0.01 threshold. Further increasing the rate to 0.7 produced even stronger convergence, reducing the differences to just 0.000002 and 0.000001, respectively. However, when the learning rate was set to 1.0, the algorithm diverged, with values growing exponentially. This confirmed that 0.7 was near optimal. I therefore selected 0.7 as the final learning rate, as it achieved the best trade-off between convergence speed and accuracy, with results far surpassing the 0.01 tolerance for both parameters.")
    
    #Question 5 - Prediction
    x_2024 = 2024
    x_2024_normalized = (x_2024 - m) / (M - m)
    y_hat_2024 = weights[0] * x_2024_normalized + weights[1]  # w * x̃ + b
 
    print("Q5: " + str(y_hat_2024))

    #Question 6 - Model Interpretation
    
    # Determine the sign of weight w
    if weights[0] > 0:
        symbol = ">"
    elif weights[0] < 0:
        symbol = "<"
    else:
        symbol = "="
    
    print("Q6a: " + symbol)
    print("Q6b: A +ve value for w signifies a direct correlation, where an increase in years corresponds to a greater number of frozen days, suggesting a trend towards colder winters. Conversely, a -ve w indicates an inverse relationship; as years increase, the number of frozen days decreases, which points to winters becoming progressively warmer. In the case where w is zero, it implies no linear relationship exists between the year and the duration of ice coverage.")

    #Question 7 - Model Limitations
    
    # w·(x* - m)/(M - m) + b = 0
    x_star = m + (M - m) * (-weights[1] / weights[0])
    
    print("Q7a: " + str(x_star))
    print("Q7b: x* is not a compelling prediction because it extrapolates a simple linear trend far beyond the range of the ice_data.csv years. The relationship between year and frozen days is noisy and likely non-linear. Potential changes in observation criteria may introduce bias in the records. The linear fit assumes constant variance across time, which the data does not guarantee. So, the predicted 0 freeze year should be treated as a rough indicator rather than a precise forecast.")