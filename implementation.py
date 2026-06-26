import torch
import torch.nn as nn
import torch.optim as optim
from torchsde import sdeint
import numpy as np

class SigSDE(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SigSDE, self).__init__()
        self.hidden_dim = hidden_dim
        self.f = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.g = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim * output_dim)
        )
        self.output_dim = output_dim

    def drift(self, t, y):
        return self.f(y)

    def diffusion(self, t, y):
        g_out = self.g(y)
        return g_out.view(y.size(0), y.size(1), self.output_dim)

def generate_signature_path(data, depth=2):
    """
    Dummy signature computation function. In practice, use a library like iisignature.
    """
    signatures = []
    for i in range(1, len(data)):
        diff = data[i] - data[i - 1]
        signatures.append(diff)
        if depth > 1:
            signatures.append(diff**2)
    return np.array(signatures).flatten()

def train_sig_sde(model, optimizer, data, num_epochs=100, dt=0.01):
    model.train()
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        batch_loss = 0.0
        for path in data:
            path = torch.tensor(path, dtype=torch.float32)
            signature = generate_signature_path(path.numpy())
            signature = torch.tensor(signature, dtype=torch.float32).unsqueeze(0)
            y0 = signature[:, :model.hidden_dim]
            t = torch.linspace(0, dt * (len(path) - 1), len(path))
            pred_path = sdeint(model, y0, t)
            loss = ((pred_path.squeeze() - path) ** 2).mean()
            batch_loss += loss
        batch_loss.backward()
        optimizer.step()
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {batch_loss.item()}")

if __name__ == '__main__':
    # Dummy data: Simulated paths
    np.random.seed(42)
    torch.manual_seed(42)
    num_paths = 10
    path_length = 50
    input_dim = 2
    hidden_dim = 4
    output_dim = 2
    dt = 0.01

    # Generate dummy data
    data = []
    for _ in range(num_paths):
        path = np.cumsum(np.random.randn(path_length, input_dim) * np.sqrt(dt), axis=0)
        data.append(path)

    # Initialize Sig-SDE model
    model = SigSDE(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Train the model
    train_sig_sde(model, optimizer, data, num_epochs=10, dt=dt)

    # Test the model
    with torch.no_grad():
        test_path = np.cumsum(np.random.randn(path_length, input_dim) * np.sqrt(dt), axis=0)
        test_signature = generate_signature_path(test_path)
        test_signature = torch.tensor(test_signature, dtype=torch.float32).unsqueeze(0)
        y0 = test_signature[:, :hidden_dim]
        t = torch.linspace(0, dt * (len(test_path) - 1), len(test_path))
        simulated_path = sdeint(model, y0, t)
        print("Simulated Path:", simulated_path.squeeze().numpy())