import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)
# Distance in miles
distances = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float32)
print(f"Distance in miles stored as tensor: {distances}")
# Delivery time in minutes
times = torch.tensor([[6.96], [12.11], [16.77], [22.21]], dtype=torch.float32)
print(f"Delivery time in minutes stored as tensor: {times}")

# define model
model = nn.Sequential(nn.Linear(1, 1))
print(f"Model is {model}")
loss_function = nn.MSELoss()
print(f"Loss function is {loss_function}")
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training loop
for epoch in range(500):
    # 0 Reset the optimizer
    optimizer.zero_grad()
    # Make Predictions
    outputs = model(distances)
    # Calculate the loss, How bad was the guess?
    loss = loss_function(outputs, times)
    # Calculate the adjustments
    loss.backward()
    # Update the model
    optimizer.step()
    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch + 1}: Loss = {loss.item()}")

with torch.no_grad():
    test_distance = torch.tensor([[7.0]], dtype=torch.float32)
    print(f"Test Distance in miles stored as tensor: {test_distance}")
    predicted_time = model(test_distance)
    print(f"Predicted time in minutes stored as tensor:  {predicted_time.item():.1f} minutes")

# Access the first (and only) layer in the sequential model
layer = model[0]

# Get weights and bias
weights = layer.weight.data.numpy()
bias = layer.bias.data.numpy()

print(f"Weight: {weights}")
print(f"Bias: {bias}")
