import sys
# sys.path.append('/Users/vrushabh/Downloads/Imitation_Learning_ICBF')
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
# import qpsolvers
import imageio
import random
# import main_check_2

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
    
global h
global Fs
global u_N

# Loading the learned NN models h, F and u_N

h = torch.load('model/ICBF_model_learned.pth')
h.eval()  # Set the model to evaluation mode

Fs = torch.load('model/system_model_neural_ode_learned.pth') #It actually system F
Fs.eval()  # Set the model to evaluation mode

u_N = torch.load('model/IL_model_learned.pth')
u_N.eval()  # Set the model to evaluation mode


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

    return u_safe.detach().numpy().flatten()



def bicycle_dynamics(state, control_input):
    x, y, theta = state[0], state[1], state[2]
    v, delta = control_input[0], control_input[1]
    
    L = 2.0  # Wheelbase. This can be adjusted based on your vehicle.
    dt = 0.1  # Time step. This can be adjusted.
    
    x_next = x + v * torch.cos(theta) * dt
    y_next = y + v * torch.sin(theta) * dt
    theta_next = theta + delta * dt
    
    return torch.stack((x_next, y_next, theta_next), dim=0)

def vehicle_discrete_augmented(state, control):
    # Bicycle Model Parameters
    L = 2.0  # Wheelbase
    lr = 1.2  # Distance from CoM to rear axle
    v = control[0]  # Velocity
    delta=control[1]
    dt=0.1
    x = state[0]
    y = state[1]
    theta = state[2]
    dx = v * np.cos(theta)
    dy = v * np.sin(theta)
    dtheta = delta
    controller=u_N  #Must use u_safe
    system=Fs
    x_next = x + dx * dt
    y_next = y + dy * dt
    theta_next = theta + dtheta * dt

    # Assuming you have a state tensor ready
    state = torch.tensor(state, requires_grad=True)  # Example state tensor with gradient tracking
    # Get control from the controller NN using state
    control = controller(state)
 
    v_next =control[0]# v + controller_dot[0] * dt
    delta_next = control[1]#delta + controller_dot[1] * dt
    return [x_next, y_next, theta_next, v_next,delta_next]
    

# Initial state z
state =[1.0,1.0,0.0]#[round(random.random(), 2) for _ in range(3)]#[0.71, 0.3 , 0.29]# [1.0, 2.0, 0.0]

# Number of iterations
num_iterations = 100

# List to store states and controls
states = []
controls = []
#Initial control input u
control = u_N(torch.tensor(state, requires_grad=True)).detach().numpy()

for _ in range(num_iterations):
    # Get control input using the controller NN
    control = u_N(torch.tensor(state, requires_grad=True)).detach().numpy() 

    ##Safe controller
    control=compute_u_safe(state,control)
    # print(control)
    # Store the current state and control
    states.append(state)
    controls.append(control)
    # print(control)
    # Get the next state and control using the vehicle dynamics function
    output = vehicle_discrete_augmented(state, control)
    # print(output)
    # Extract state and control from the output
    state = np.array(output[:-2]).astype(np.float32) # Assuming the state has 3 values (x, y, theta)
    control = [o.detach().numpy().astype(np.float32) for o in output[-2:]]


# Extract x, y, and theta values from the states
x_values = [s[0] for s in states]
y_values = [s[1] for s in states]
theta_values = [s[2] for s in states]

# Create subplots
fig, axs = plt.subplots(3, 1, figsize=(10, 8))

# Plot x values
axs[0].plot(x_values, label='x', color='red')
axs[0].set_title('x values over iterations')
axs[0].set_ylabel('x')
axs[0].legend()

# Plot y values
axs[1].plot(y_values, label='y', color='green')
axs[1].set_title('y values over iterations')
axs[1].set_ylabel('y')
axs[1].legend()

# Plot theta values
axs[2].plot(theta_values, label='theta', color='blue')
axs[2].set_title('theta values over iterations')
axs[2].set_ylabel('theta')
axs[2].set_xlabel('Iterations')
axs[2].legend()
plt.tight_layout()
plt.show()

# Create subplots
fig, axs = plt.subplots(1, 1, figsize=(10, 8))
# Plot x-y plane
axs.plot(x_values,y_values, label='theta', color='blue')
circle = plt.Circle((0.5, 0.5), 0.2, color='orange', fill=True)
axs.add_artist(circle)
axs.set_title('x vs y')
axs.set_ylabel('y')
axs.set_xlabel('x')
axs.legend()

# Display the plots
plt.tight_layout()
plt.show()