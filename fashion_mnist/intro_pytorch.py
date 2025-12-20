import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np

def get_data_loader(training = True):
    """
    INPUT: An optional boolean argument (default value is True for training dataset)
    RETURNS: Dataloader for the training set (if training = True) or the test set (if training = False)
    """
    transform_mnist = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
        ])

    if training:
        data_set = datasets.FashionMNIST('./data', train = True, download = True, transform = transform_mnist)
    else:
        data_set = datasets.FashionMNIST('./data', train = False, transform = transform_mnist)

    if training:
        loader = torch.utils.data.DataLoader(data_set, batch_size=64, shuffle=True)
    else:
        # Test loader should not be shuffled
        loader = torch.utils.data.DataLoader(data_set, batch_size=64, shuffle=False)

    return loader

def build_model():
    """
    RETURNS:
        An untrained neural network model with
1. A Dense layer with 128 nodes and a ReLU activation.
2. A Dense layer with 64 nodes and a ReLU activation.
3. A Dense layer with 10 nodes.
    """
    input_features = 28 * 28
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(input_features, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10))
    return model

def build_deeper_model():
    """
    RETURNS:
        An untrained neural network model
    """
    input_features = 28 * 28
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(input_features, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 10)
    )
    return model

def train_model(model, train_loader, criterion= nn.CrossEntropyLoss(), T = 18):
    """
    INPUT: model - the model produced by the previous function
        train_loader - the train DataLoader produced by the first function
        criterion - cross-entropy
        T - number of epochs for training
    optimizer option 1 : stochastic gradient descent (SGD) with a learning rate of 0.001 and momentum of 0.9
    """
    opt = optim.Adam(model.parameters(), lr=0.001)

    # Set the model to training mode
    model.train()

    for epoch in range(T):  # loop over the dataset multiple times
        running_loss = 0.0
        correct = 0
        total = 0

        for i, data in enumerate(train_loader, 0):
            # get the inputs; data is a list of [inputs, labels]
            inputs, labels = data

            # zero the parameter gradients
            opt.zero_grad()

            # forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            opt.step()

            running_loss += loss.item() * labels.size(0)

            # --- ACCURACY CALCULATION ---
            # Get the predicted class (the one with the highest logit)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        # Calculate final metrics for the epoch
        avg_loss = running_loss / total
        accuracy = 100 * correct / total

        print(f'Train Epoch: {epoch}  Accuracy: {correct}/{total}({accuracy:.2f}%) Loss: {avg_loss :.3f}')

def evaluate_model(model, test_loader, criterion = nn.CrossEntropyLoss(), show_loss = True):
    """
    INPUT: 
        model - the trained model produced by the previous function
        test_loader - the test DataLoader
        criterion - cross-entropy
    """
    correct = 0
    total = 0
    test_loss = 0.0

    # Set model to evaluation mode (disables dropout, etc.)
    model.eval()

    with torch.no_grad():
        for data, labels in test_loader:
            # calculate outputs by running images through the network
            outputs = model(data)

            test_loss += criterion(outputs, labels).item() * labels.size(0)

            # the class with the highest energy is what we choose as prediction
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = test_loss / total
    accuracy = 100 * correct / total

    if show_loss:
        print(f'Average loss: {avg_loss:.4f}')
    print(f'Accuracy: {accuracy:.2f}%')

def predict_label(model, test_images, index):
    """
    INPUT: model - the trained model
        test_images - a tensor. test image set of shape Nx1x28x28
        index - specific index i of the image to be tested: 0 <= i <= N - 1
    """
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot']

    model.eval()

    with torch.no_grad():
        logits = model(test_images)
        prob_batch = F.softmax(logits, dim=1)

    prob_at_index = prob_batch[index]
    top_p, top_class_indices = prob_at_index.topk(3, dim=0)
    top_p_list = top_p.tolist()
    top_class_indices_list = top_class_indices.tolist()

    for i in range(3):
        # Get the class name using the index
        label_name = class_names[top_class_indices_list[i]]
        # Get the probability and format it to two decimal places
        probability_percent = top_p_list[i] * 100

        print(f"{label_name}: {probability_percent:.2f}%")

if __name__ == '__main__':
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_loader = get_data_loader()
    test_loader = get_data_loader(False)

    model = build_deeper_model()

    criterion = nn.CrossEntropyLoss()
    train_model(model, train_loader, criterion, 50)

    evaluate_model(model, test_loader, criterion, True)

    test_images = next(iter(test_loader))[0]
    predict_label(model, test_images, 1)