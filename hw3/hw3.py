import torch
import torch.nn as nn
import torch.optim as optim
import math
from torchvision import datasets, transforms
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --- 1. Define the Network Architecture ---
# As specified: d=784(28 pixels wide by 28 pixels high), h=128, k=10
# ŷ = softmax(W2 * sigmoid/relu(W1 * x))
# output the raw logits W2 * sigmoid/relu(W1 * x) and use nn.CrossEntropyLoss, which efficiently combines softmax and NLL.
class TwoLayerNet(nn.Module):
    def __init__(self, d=784, h=128, k=10):
        super(TwoLayerNet, self).__init__()
        self.fc1 = nn.Linear(d, h)  # W1 (h x d)
        # Q3.3: self.activation = nn.Sigmoid()
        # Q3.5 relu
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(h, k)  # W2 (k x h)
        self.d = d

    def forward(self, x):
        # Flatten the 1x28x28 image into a 784-dimensional vector
        x = x.view(-1, self.d)

        # First layer: a1 = W1*x
        x = self.fc1(x)

        # Activation: h1 = sigmoid/relu(a1)
        x = self.activation(x)

        # Second layer (output logits): a2 = W2*h1
        x = self.fc2(x)
        return x

# --- 2. Define the Custom Weight Initialization ---
# "sample i.i.d. from the uniform distribution on [± 1/√k],
# k is the input dimension of that layer"
def init_weights(m):
    if isinstance(m, nn.Linear):
        # k is the input dimension
        k = m.in_features
        bound = 1.0 / math.sqrt(k)

        # Initialize weights W
        nn.init.uniform_(m.weight, -bound, bound)

        # Question didn't specify bias init, so we'll zero them (which is a common and good practice).
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# --- 3. Load Data ---
# convert images to Tensors and normalize pixel values to [0, 1]
raw_train_data = datasets.MNIST(
    './data', train=True, download=True
)

#   for Q3.4 .mean() and .std() on the entire tensor compute the
#    global mean and std of all 60,000 * 28 * 28 pixels.
data = raw_train_data.data.float() / 255.0
mean = data.mean()
std = data.std()

tt = transforms.Compose([
    transforms.ToTensor(), # Scales data to [0, 1]
    transforms.Normalize((mean.item(),), (std.item(),)) # (x - mean) / std
])

train_data = datasets.MNIST(
    './data',
    train=True,
    transform=tt,
    download=True
)

test_data = datasets.MNIST(
    './data',
    train=False,
    transform=tt,
    download=True
)

# Create DataLoaders
# Batch size 1 for training as specified
train_loader = torch.utils.data.DataLoader(
    train_data, batch_size=1, shuffle=True
)
# Use a larger batch size for testing for speed
test_loader = torch.utils.data.DataLoader(
    test_data, batch_size=1000, shuffle=False
)

# --- 4. Initialize Model, Loss, and Optimizer ---
model = TwoLayerNet()
model.apply(init_weights)  # Apply our custom initialization

# nn.CrossEntropyLoss combines softmax() and NLLLoss() in one.
# It expects raw logits from the model and class indices as labels.
criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(model.parameters(), lr=1e-3)

# --- 5. Training Loop ---
num_epochs = 5
n_total_steps = len(train_loader)  # 60,000

print(f"Starting training for {num_epochs} epochs...")
print("This will take a few minutes due to batch size = 1.")

for epoch in range(num_epochs):

    # Accumulators for epoch-wide stats
    running_loss = 0.0
    correct_train = 0
    total_train = 0

    model.train()  # Set model to training mode

    for i, (images, labels) in enumerate(train_loader):
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # --- Update epoch statistics ---
        running_loss += loss.item()

        # Get training accuracy
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()

    # (1) Report average loss for the epoch
    avg_loss = running_loss / n_total_steps

    # (2) Report average training accuracy for the epoch
    avg_train_acc = 100 * correct_train / total_train

    print('---')
    print(f'Epoch [{epoch + 1}/{num_epochs}]')
    print(f'  (1) Average Training Loss: {avg_loss:.4f}')
    print(f'  (2) Training Accuracy: {avg_train_acc:.2f} %')

print('---')
print('Finished Training.')

# --- 6. Testing ---
# (3) Report the test accuracy after training

correct_test = 0
total_test = 0

model.eval()  # Set model to evaluation mode

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)

        # Get test accuracy
        _, predicted = torch.max(outputs.data, 1)
        total_test += labels.size(0)
        correct_test += (predicted == labels).sum().item()

test_accuracy = 100 * correct_test / total_test
print(f'  (3) Final Test Accuracy: {test_accuracy:.2f} %')

# --- 7. Evaluation and Confusion Matrix ---
print('Generating confusion matrix...')

all_labels = []
all_preds = []

model.eval()

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)

        # Store predictions and labels
        all_preds.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

# Calculate the confusion matrix
cm = confusion_matrix(all_labels, all_preds)

# Plot the confusion matrix
plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,  # Show the counts in each cell
    fmt='d',  # Format as integer
    cmap='Blues',  # Color map
    xticklabels=range(10),
    yticklabels=range(10)
)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix for ReLU Model (Test Set)')
plt.show()

# --- Manual Analysis (for the report) ---
# Sum errors for each true class (row)
row_sums = np.sum(cm, axis=1)
row_errors = row_sums - np.diag(cm)
most_mislabeled_class = np.argmax(row_errors)
print(f"\nAnalysis Report:")
print(
    f"(1) Most mislabeled ground truth class: {most_mislabeled_class} (Total Errors: {row_errors[most_mislabeled_class]})")

# Find the largest off-diagonal element
np.fill_diagonal(cm, 0)  # Zero out the diagonal to find max error
max_error = np.max(cm)
max_error_coords = np.unravel_index(np.argmax(cm), cm.shape)
print(f"(2) Most confused pair: True: {max_error_coords[0]}, Predicted: {max_error_coords[1]} (Count: {max_error})")