import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from gnn_model import DHN_GNN
import os

print("--- GNN TRAINING SESSION ---")

# 1. SETUP & CONFIGURATION
# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Parameters
HIDDEN_SIZE = 48
NUM_LAYERS = 3
LEARNING_RATE = 0.001
EPOCHS = 5
BATCH_SIZE = 40  # Number of timesteps to train on at once (conceptually)
TARGET_DT = 300.0 # Target timestep for the model (User Request)
DATA_DT = 20.0    # Timestep of the source data

# 2. LOAD DATA
print("Loading CSV datasets...")
data_dir = 'pinn_training_data/graph_csvs'

nodes_df = pd.read_csv(os.path.join(data_dir, 'nodes_static.csv'))
edges_df = pd.read_csv(os.path.join(data_dir, 'edges.csv'))
globals_df = pd.read_csv(os.path.join(data_dir, 'globals.csv'))

# 3. PREPARE STATIC GRAPH STRUCTURE
# The topology (which node connects to which) is constant for all timesteps.
# We build the 'edge_index' once.
# Note: In edges.csv, 'source_node' and 'target_node' are consistent per pipe_index.
# We just need one snapshot of connectivity.
unique_pipes = edges_df[['pipe_index', 'source_node', 'target_node']].drop_duplicates()
unique_pipes = unique_pipes.sort_values('pipe_index') # Ensure sorted by pipe index 0,1,2...

source = torch.tensor(unique_pipes['source_node'].values, dtype=torch.long)
target = torch.tensor(unique_pipes['target_node'].values, dtype=torch.long)
edge_index = torch.stack([source, target], dim=0).to(device)

print(f"Graph Structure: {len(nodes_df)} Nodes, {len(unique_pipes)} Edges")

# 4. PREPARE DYNAMIC FEATURES (Tensors)
# We need to reshape the flat CSVs into [Timesteps, Num_Elements, Num_Features]

# Get unique timesteps and sort them
timesteps = globals_df['timestep'].unique()
timesteps.sort()
num_timesteps = len(timesteps)

print("Reshaping data into tensors...")

# --- Global Features [Timesteps, 3] ---
# Features: [Time, T_ambient, T_supply]
# Normalize Time (0 to 1) just for stability
t_min, t_max = globals_df['timestep'].min(), globals_df['timestep'].max()
globals_df['time_norm'] = (globals_df['timestep'] - t_min) / (t_max - t_min + 1e-5)

global_features = ['time_norm', 'T_ambient', 'T_supply_inlet']
# Use pivot or just ensure order matches sorted timesteps
u_tensor = torch.tensor(globals_df.sort_values('timestep')[global_features].values, dtype=torch.float).to(device)

# --- Node Features [Num_Nodes, 1] ---
# Static features only: [node_type]
# x is constant across time in this setup (unless we added pressure history)
x_tensor = torch.tensor(nodes_df[['node_type']].values, dtype=torch.float).to(device)

# --- Edge Features [Timesteps, Num_Edges, 14] ---
# Features: [Velocity, Length, Diameter, Insulation] + [T_0 ... T_9]
print("Loading edge profiles...")

# Define columns
base_cols = ['velocity', 'total_pipe_length', 'diameter_inner', 'd_ins_out']
profile_cols = [f'T_{i}' for i in range(10)]
all_feat_cols = base_cols + profile_cols

# Sort edges_df by timestep then pipe_index to ensure correct ordering
# Since create_graph_dataset.py already did the heavy lifting, we just sort to be safe.
edges_sorted = edges_df.sort_values(['timestep', 'pipe_index'])

num_edges = len(unique_pipes)
num_features = len(all_feat_cols) # 4 + 10 = 14

# Reshape
# Expected total rows = num_timesteps * num_edges
try:
    edge_attr_all = edges_sorted[all_feat_cols].values
    edge_attr_tensor = torch.tensor(edge_attr_all, dtype=torch.float)
    edge_attr_tensor = edge_attr_tensor.view(num_timesteps, num_edges, num_features).to(device)
except RuntimeError as e:
    print(f"Error reshaping edge data: {e}")
    print(f"Expected {num_timesteps * num_edges} rows, got {len(edges_sorted)}")
    exit()

# 5. INITIALIZE MODEL
# Input Dimensions:
node_dim = x_tensor.shape[1]      # 1 (Node Type)
edge_dim = edge_attr_tensor.shape[2] # 14 (Vel, L, D, Ins, T0..T9)
global_dim = u_tensor.shape[1]    # 3 (Time, Amb, Supply)
output_dim = 10                   # Predict 10 spatial points

model = DHN_GNN(node_dim, edge_dim, global_dim, 
                hidden_size=HIDDEN_SIZE, 
                num_layers=NUM_LAYERS,
                output_dim=output_dim).to(device)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE) # AdamW for better regularization
criterion = nn.MSELoss() # Standard Error for Temperature Profile

print(f"Model initialized. Inputs: {edge_dim}, Outputs: {output_dim}")
print(f"Trainable params: {sum(p.numel() for p in model.parameters())}")

# 6. TRAINING LOOP
# Task: Predict Temperature at t+1 given state at t
print("\nStarting Training...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    # We iterate through time (Snapshot to Snapshot)
    # We stop at -1 because we need a "next step" to predict
    
    # Calculate step skip for TARGET_DT
    step_skip = int(TARGET_DT / DATA_DT)
    print(f"Training with dt={TARGET_DT}s (skipping {step_skip} data steps of {DATA_DT}s)")
    
    # BATCHING OPTIMIZATION: Instead of loop size 1, we can batch multiple timesteps.
    # However, GNNs on snapshots are tricky to batch parallelly without "Batch" object from PyG.
    # Given the small graph size, batching might just add overhead vs overhead of python loop.
    # But 4000 steps loop is slow.
    
    # Let's try a simple accumulation of gradients (Gradient Accumulation) 
    # or just stick to the loop but maybe pre-fetch?
    
    # Actually, the biggest bottleneck is likely the Python loop overhead calling the GPU 4000 times.
    # A true batching would involve creating a Batch of graphs.
    
    # For now, let's keep the loop but maybe print less often.
    
    for t in range(0, num_timesteps - step_skip):
        
        # --- PREPARE INPUTS (at time t) ---
        # Current Edge State
        edge_attr_t = edge_attr_tensor[t] 
        # Current Global State
        u_t = u_tensor[t].unsqueeze(0) # [1, 3]
        
        # --- PREPARE TARGET (at time t+step_skip) ---
        # With Physics Backbone: Target is still Total Residual
        # Model outputs: (Physics_Advected - Current) + GNN_Correction
        # Loss Target: (Next - Current)
        # So we compare Model_Output vs (Next - Current) directly.
        
        # Extract just the temperature profile columns (last 10 columns)
        current_profile = edge_attr_tensor[t, :, -10:] # [Num_Edges, 10]
        next_profile = edge_attr_tensor[t+step_skip, :, -10:]  # [Num_Edges, 10]
        
        target_residual = next_profile - current_profile
        
        # --- FORWARD PASS ---
        optimizer.zero_grad()
        
        # Predict Residual Vector
        # Note: Pass dt=TARGET_DT
        # Model now returns (total_residual, correction_residual)
        predicted_residual, _ = model(x_tensor, edge_index, edge_attr_t, u_t, dt=TARGET_DT)
        
        # --- LOSS ---
        loss = criterion(predicted_residual, target_residual)
        
        # --- BACKPROP ---
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        if t % 500 == 0:
            print(f"  [Epoch {epoch+1}] Step {t}: Loss = {loss.item():.6f}")

    avg_loss = total_loss / (num_timesteps - step_skip)
    print(f"Epoch {epoch+1}/{EPOCHS} Completed. Average Loss: {avg_loss:.6f}")

# 7. SAVE MODEL
torch.save(model.state_dict(), 'gnn_dhn_model.pth')
print("\nTraining Complete. Model saved as 'gnn_dhn_model.pth'")

