import os
# FIX: Handle OpenMP conflict (PyTorch vs NumPy/Matplotlib)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from gnn_model import DHN_GNN

print("--- FULL AI SIMULATION & BENCHMARK ---")

# 1. SETUP
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Parameters
HIDDEN_SIZE = 64
NUM_LAYERS = 3
data_dir = 'pinn_training_data/graph_csvs'

# 2. LOAD DATA
print("Loading data...")
nodes_df = pd.read_csv(os.path.join(data_dir, 'nodes_static.csv'))
edges_df = pd.read_csv(os.path.join(data_dir, 'edges.csv'))
globals_df = pd.read_csv(os.path.join(data_dir, 'globals.csv'))

# 3. RECONSTRUCT GRAPH TENSORS
unique_pipes = edges_df[['pipe_index', 'source_node', 'target_node']].drop_duplicates().sort_values('pipe_index')
source = torch.tensor(unique_pipes['source_node'].values, dtype=torch.long)
target = torch.tensor(unique_pipes['target_node'].values, dtype=torch.long)
edge_index = torch.stack([source, target], dim=0).to(device)

# Global Features
t_min, t_max = globals_df['timestep'].min(), globals_df['timestep'].max()
globals_df['time_norm'] = (globals_df['timestep'] - t_min) / (t_max - t_min + 1e-5)
global_features = ['time_norm', 'T_ambient', 'T_supply_inlet']
u_tensor = torch.tensor(globals_df.sort_values('timestep')[global_features].values, dtype=torch.float).to(device)

# Node Features
x_tensor = torch.tensor(nodes_df[['node_type']].values, dtype=torch.float).to(device)

# 4. LOAD MODEL
print("Loading trained model...")
# Dimensions must match training
node_dim = x_tensor.shape[1]      # 1
edge_dim = 14                     # 14 (Vel, L, D, Ins, T_0...T_9)
global_dim = u_tensor.shape[1]    # 3
output_dim = 10                   # 10 spatial points

# Define simulation parameters
num_timesteps = len(globals_df)
num_edges = len(unique_pipes)

model = DHN_GNN(node_dim, edge_dim, global_dim, 
                hidden_size=HIDDEN_SIZE, 
                num_layers=NUM_LAYERS,
                output_dim=output_dim).to(device)
try:
    model.load_state_dict(torch.load('gnn_dhn_model.pth', map_location=device))
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: 'gnn_dhn_model.pth' not found. Train the model first!")
    exit()
model.eval()

# 5. FULL SIMULATION LOOP
print(f"\nStarting Full Network Simulation ({num_timesteps} steps)...")

# Initialize State (t=0)
# We need to construct the 14-dim input vector from edges_sorted
# But edges_sorted only has the base features. We need to grab the profile columns T_0...T_9
base_cols = ['velocity', 'total_pipe_length', 'diameter_inner', 'd_ins_out']
profile_cols = [f'T_{i}' for i in range(10)]
all_feat_cols = base_cols + profile_cols

# We need to pivot/group edges_df again to get the full feature set as a tensor
# Since we just need to validate, let's just grab the tensor we would use in training
# Warning: This reconstructs the whole dataset in memory which might be slow but robust
print("Reconstructing full edge tensor with profiles...")
edges_grouped_full = edges_df.sort_values(['timestep', 'pipe_index'])
edge_attr_all = edges_grouped_full[all_feat_cols].values
edge_attr_tensor = torch.tensor(edge_attr_all, dtype=torch.float)
edge_attr_tensor = edge_attr_tensor.view(num_timesteps, num_edges, len(all_feat_cols)).to(device)

current_edge_state = edge_attr_tensor[0].clone() # [Num_Edges, 14]

# Storage for results (Track Mean Temperature for simple plotting)
# Shape: [Timesteps, Num_Pipes]
ai_temperatures = np.zeros((num_timesteps, num_edges))
# Ground Truth Mean Temperature (average of profile)
physics_temperatures = edge_attr_tensor[:, :, 4:].mean(dim=2).cpu().numpy() 

# Save initial state (Mean of profile)
ai_temperatures[0] = current_edge_state[:, 4:].mean(dim=1).cpu().numpy()

with torch.no_grad():
    for t in range(0, num_timesteps - 1):
        if t % 500 == 0:
            print(f"Simulating Step {t}/{num_timesteps}...")
            
        # Prepare Input
        u_t = u_tensor[t].unsqueeze(0)
        
        # Inject Real Hydraulics (Velocity) for the NEXT step
        real_hydraulics = edge_attr_tensor[t, :, :4] # [Vel, L, D, Ins]
        
        input_state = current_edge_state.clone()
        input_state[:, :4] = real_hydraulics # Update physics props
        # input_state[:, 4:] is the Temperature Profile from previous step
        
        # Predict Residual Vector [Num_Edges, 10]
        # Pass dt=20.0
        predicted_residual = model(x_tensor, edge_index, input_state, u_t, dt=20.0)
        
        # Update State
        # Model returns TOTAL residual (Physics + AI Correction)
        # Note: The 'forward' method in GNN now returns the TOTAL residual (physics_residual + correction)
        # So we add this directly to current state to get next state.
        
        # Wait, let's verify gnn_model.py forward return.
        # It returns 'total_residual = physics_residual + correction_residual'
        # physics_residual = advected - current
        # So total_residual = (advected - current) + correction
        # new_state = current + total_residual = advected + correction
        
        current_edge_state[:, 4:] = current_edge_state[:, 4:] + predicted_residual
        
        # Store Mean Temperature for this timestep
        ai_temperatures[t+1] = current_edge_state[:, 4:].mean(dim=1).cpu().numpy()

# 6. CALCULATE GLOBAL METRICS (Heat Loss)
# Heat Loss ~= Sum( (T_pipe - T_amb) * Length * U_value )
# We need to reconstruct this from our predictions
print("\nCalculating Network Performance Metrics...")

# We need U-values (Thermal Resistance). 
# Since we don't have them explicitly in the tensor, we can approximate 
# or just compare "Mean Network Temperature" which is a proxy for energy state.

# Metric 1: Mean Network Temperature Over Time
ai_mean_temp = np.mean(ai_temperatures, axis=1)
phys_mean_temp = np.mean(physics_temperatures, axis=1)

# Metric 2: RMSE per pipe
rmse_per_pipe = np.sqrt(np.mean((ai_temperatures - physics_temperatures)**2, axis=0))

# 7. PLOTTING
print("Generating Plots...")

# Figure 1: Global Network Temperature (Energy State)
plt.figure(figsize=(12, 6))
plt.plot(phys_mean_temp, label='Physics (Ground Truth)', color='black', linewidth=2)
plt.plot(ai_mean_temp, label='AI Simulator', color='red', linestyle='--', linewidth=2)
plt.title("Average Network Temperature Over Time")
plt.xlabel("Timesteps")
plt.ylabel("Avg Temp [°C]")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("ai_benchmark_global.png")
print("Saved: ai_benchmark_global.png")

# Figure 2: Detailed Pipe Profiles (First 5 Pipes)
fig, axes = plt.subplots(5, 1, figsize=(10, 15), sharex=True)
for i in range(5):
    ax = axes[i]
    ax.plot(physics_temperatures[:, i], label='Physics', color='black')
    ax.plot(ai_temperatures[:, i], label='AI', color='red', linestyle='--')
    ax.set_ylabel(f'Pipe {i} [°C]')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
axes[-1].set_xlabel("Timesteps")
plt.suptitle("Detailed Pipe Temperature Trajectories")
plt.tight_layout()
plt.savefig("ai_benchmark_pipes.png")
print("Saved: ai_benchmark_pipes.png")

# Figure 3: Error Distribution
plt.figure(figsize=(10, 6))
plt.bar(range(num_edges), rmse_per_pipe, color='orange')
plt.title("Prediction Error (RMSE) per Pipe")
plt.xlabel("Pipe Index")
plt.ylabel("RMSE [°C]")
plt.grid(True, alpha=0.3, axis='y')
plt.savefig("ai_benchmark_error.png")
print("Saved: ai_benchmark_error.png")

# 8. SAVE RAW DATA
print("Saving raw prediction data...")
df_ai_results = pd.DataFrame(ai_temperatures, columns=[f'pipe_{i}' for i in range(num_edges)])
df_ai_results['timestep'] = range(num_timesteps)
df_ai_results.to_csv("ai_full_simulation_results.csv", index=False)
print("Saved: ai_full_simulation_results.csv")

print("\n--- BENCHMARK COMPLETE ---")
