import torch
import numpy as np
import pandas as pd
import os
from gnn_model import DHN_GNN

class GNNPredictor:
    def __init__(self, model_path, static_data, device=None):
        # OPTIMIZATION: Default to CPU for small networks (like 17 pipes) to avoid CUDA overhead
        self.device = device if device else torch.device('cpu') 
        # self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.static_data = static_data
        
        # Load Model Parameters (Must match training!)
        # UPDATE: Matching the saved checkpoint dimensions (Small Model)
        self.HIDDEN_SIZE = 48
        self.NUM_LAYERS = 3
        
        # Initialize Model
        # We need to know dimensions. 
        # Node Dim: 1 (Type)
        # Edge Dim: 14 (Vel, L, D, Ins, T_0...T_9)
        # Global Dim: 3 (Time, Amb, Supply)
        # Output Dim: 10 (Spatial Profile Residuals)
        self.model = DHN_GNN(node_in_dim=1, edge_in_dim=14, global_in_dim=3, 
                             hidden_size=self.HIDDEN_SIZE, num_layers=self.NUM_LAYERS,
                             output_dim=10)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            print(f"[[ GNN ]] Model loaded from {model_path} (Spatial Profile Mode)")
            
            # OPTIMIZATION: JIT Script the model
            # This fuses layers and removes Python interpreter overhead during forward pass
            # DISABLED for Skip-Step Optimization: JIT struggles with optional None types in cached_correction
            # try:
            #     self.model = torch.jit.script(self.model)
            #     print("[[ GNN ]] Model successfully JIT-compiled for faster inference.")
            # except Exception as e:
            #     print(f"[[ GNN ]] WARNING: JIT compilation failed. Running in eager mode. Error: {e}")
                
        else:
            raise FileNotFoundError(f"GNN Model not found at {model_path}")
            
        # Pre-compute Static Tensors
        self._prepare_static_tensors()
        
    def _prepare_static_tensors(self):
        # 1. Graph Structure (Edge Index)
        # We need to match the edge ordering used in training (pipe_index sorted)
        # StaticData.Pipes has [Source, Target]
        source_nodes = self.static_data.Pipes[:, 0].astype(int)
        target_nodes = self.static_data.Pipes[:, 1].astype(int)
        
        # In training, we sorted by pipe_index. StaticData.Pipes is indexed by pipe_index by default.
        edge_arr = np.stack([source_nodes, target_nodes], axis=0)
        self.edge_index = torch.tensor(edge_arr, dtype=torch.long).to(self.device)
        
        # 2. Node Features (Static Type)
        node_features = np.zeros((self.static_data.nbNodes, 1))
        node_features[self.static_data.supplyNodes, 0] = 1 
        node_features[self.static_data.returnNodes, 0] = -1
        self.x_tensor = torch.tensor(node_features, dtype=torch.float).to(self.device)
        
        # 3. Static Edge Features (L, D, Ins)
        # We prepare a base tensor [Num_Pipes, 3]
        # Cols: Length, Diameter, Insulation
        self.pipe_lengths = self.static_data.Pipes_l
        self.pipe_diams = self.static_data.Pipes_d
        
        # Insulation: We need to look it up like in process_data.py
        # This is a bit slow to do every step, so we cache it.
        insulation_dims = []
        for i in range(self.static_data.nbPipes):
            dn = self.static_data.Pipes_DN[i]
            # Handle potential None or missing keys
            try:
                d_ins = self.static_data.pipe_dimensions[dn]['d_ins_out']
            except:
                d_ins = 0.0 # Default fallback
            insulation_dims.append(d_ins)
            
        self.static_edge_props = np.column_stack([
            self.pipe_lengths,
            self.pipe_diams,
            np.array(insulation_dims)
        ])
        
        # Optimize: Store static props as a permanent tensor on device
        self.static_props_tensor = torch.tensor(self.static_edge_props, dtype=torch.float).to(self.device)
        
        # Cache for Skip-Step Optimization
        self.cached_correction = None

    def predict(self, current_profiles, velocities, t_ambient, t_supply, timestep_idx, dt=20.0, max_timesteps=4321, use_cache=False):
        """
        current_profiles: np.array [Num_Pipes, 10] (Current 10-point Temp Profile)
        velocities: np.array [Num_Pipes]
        """
        with torch.no_grad():
            # 1. Build Global Tensor [1, 3] -> [TimeNorm, Amb, Supply]
            # FIX: Use Cyclical Time Embedding instead of Linear 0-1 Normalization
            # Original: time_norm = timestep_idx / max_timesteps
            # Problem: If simulation runs longer than max_timesteps (e.g., 30 days vs 1 day training), 
            # time_norm > 1.0, which is Out-Of-Distribution for the NN.
            
            # Since the GNN was trained with time_norm in [0, 1], we must cap it or cycle it.
            # Assuming 'max_timesteps' corresponds to ~24 hours (4320 steps @ 20s).
            # We can use modulo to simulate "Time of Day" which is physically relevant (daily cycle).
            
            # Calculate time in seconds based on current timestep index and dt
            current_time_seconds = timestep_idx * dt
            seconds_per_day = 24 * 3600
            
            # Normalize to [0, 1] based on 24h cycle
            time_norm = (current_time_seconds % seconds_per_day) / seconds_per_day
            
            u = torch.tensor([[time_norm, t_ambient, t_supply]], dtype=torch.float, device=self.device)
            
            # 2. Build Dynamic Edge Tensor [Num_Pipes, 14]
            # Input Features: [Velocity, Length, Diameter, Insulation] + [T_0...T_9]
            
            # Convert inputs to tensors directly on device
            # Avoid reshape copying if possible, but view is cheap.
            
            # OPTIMIZATION: Avoid creating new tensors from numpy arrays if possible or do it efficiently.
            # torch.as_tensor is good, but maybe we can reuse a buffer if size is constant?
            # For now, as_tensor is fine.
            
            vel_tensor = torch.as_tensor(velocities, dtype=torch.float, device=self.device).view(-1, 1)
            temp_tensor = torch.as_tensor(current_profiles, dtype=torch.float, device=self.device) # [N, 10]
            
            # Use pre-computed static tensor (already on device)
            # Concatenate order must match training: [Vel, StaticProps, Temp]
            edge_attr = torch.cat([vel_tensor, self.static_props_tensor, temp_tensor], dim=1)
            
            # 3. Run Model
            # Returns Predicted Residual [Num_Pipes, 10]
            # Pass the actual timestep size 'dt'
            # To optimize, we ensure nograd is strictly followed and minimal cpu-gpu transfers
            
            # NOTE: We cast dt to tensor here to match the JIT-compiled expectation if needed, 
            # but JIT should handle float->Tensor conversion if annotated correctly.
            # However, since we removed the annotation in gnn_model.py to fix JIT error, 
            # let's pass a float and let the model handle it (it does casting inside).
            
            cache_input = self.cached_correction if use_cache else None
            
            pred_residual, new_correction = self.model(self.x_tensor, self.edge_index, edge_attr, u, dt=float(dt), cached_correction=cache_input)
            
            # Update cache if we ran the full model (use_cache=False)
            if not use_cache:
                self.cached_correction = new_correction
            
            # Non-blocking transfer if possible, but we need result immediately
            return pred_residual.cpu().numpy()


