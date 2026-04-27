import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
import random

# Assume that the classes SimpleNN, BicycleODEFunc, and NNController are defined as provided
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(2, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 128)
        self.fc4 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.tanh(self.fc4(x))
        return x
    
class BicycleODEFunc(nn.Module):
    def __init__(self):
        super(BicycleODEFunc, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 3)
        )

    def forward(self, t, state_control):
        return self.net(state_control)
    
# Neural Network Model
class NNController(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(NNController, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.fc4 = nn.Linear(256, 256)
        self.fc5 = nn.Linear(256, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = torch.relu(self.fc4(x))
        x = self.fc5(x)
        return x
# Load the pre-trained models (assuming they are in the current directory)
h = torch.load('model/ICBF_model_learned.pth')
Fs = torch.load('model/system_model_neural_ode_learned.pth')
u_N = torch.load('model/IL_model_learned.pth')

# Define the function to compute u_safe
def compute_u_safe(z, u, delta_t=0.1, alpha=0.1):
    # Convert inputs to tensors
    z_tensor = torch.tensor(z, dtype=torch.float32).unsqueeze(0)
    u_tensor = torch.tensor(u, dtype=torch.float32).unsqueeze(0)

    # Ensure the tensors have gradient tracking
    z_tensor.requires_grad_(True)
    u_tensor.requires_grad_(True)

    # Get the gradients of h with respect to d
    h.eval()
    h_out = h(z_tensor[:, :2])
    h_grads = torch.autograd.grad(h_out, z_tensor, create_graph=True)[0]

    # Get the outputs of Fs
    Fs.eval()
    state_control = torch.cat([z_tensor, u_tensor], dim=1)
    Fs_out = Fs(0, state_control)

    # Compute h1
    h1 = torch.sum(h_grads[:, :2] * Fs_out[:, :2], dim=1)

    # Compute u1
    u_N.eval()
    u_N_out = u_N(z_tensor)
    u_N_grads = torch.autograd.grad(u_N_out, z_tensor, grad_outputs=torch.ones_like(u_N_out), create_graph=True)[0]
    u1 = (u_N_grads * Fs_out).sum(dim=1)

    # Compute p and q
    p = torch.autograd.grad(h1, u_tensor, grad_outputs=torch.ones_like(h1), create_graph=True)[0]
    q = -((torch.autograd.grad(h1, z_tensor, grad_outputs=torch.ones_like(h1), create_graph=True)[0] * Fs_out).sum() \
        + (p * u1).sum() \
        + alpha * h1)

    # Compute v_star
    if q.item() > 0:
        v_star = (q / torch.norm(p) ** 2) * p
    else:
        v_star = torch.zeros_like(p)

    # Compute the safe control input u_safe
    u_safe = u_N_out + v_star * delta_t

    return u_safe.detach().numpy().flatten(),p,q,v_star

# Example usage
z = [0.5, -0.5, 1.0] # Example state
state =[round(random.random(), 2) for _ in range(3)]
u = [0.1, 0.2] # Example control input
u_safe,p,q,v_star = compute_u_safe(state, u)
print(u_safe)
print(p)
print(q)
print(v_star)



