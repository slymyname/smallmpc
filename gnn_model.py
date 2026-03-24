import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing

class MLP(nn.Module):
    """
    A simple Multi-Layer Perceptron (Feed-Forward Neural Network).
    Used as the building block for the GNN's internal functions.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.net(x)

class InteractionNetworkLayer(MessagePassing):
    """
    One layer of the Graph Neural Network.
    It simulates one step of physical interaction (Advection/Mixing).
    """
    def __init__(self, hidden_size):
        # aggr='add' means we sum up the messages (like summing mass flows)
        super(InteractionNetworkLayer, self).__init__(aggr='add', flow='source_to_target')
        
        # 1. Edge Model: Updates edge state based on source node, target node, and its own previous state
        # Input: [Source_Node_Latent, Target_Node_Latent, Edge_Latent] -> Output: [New_Edge_Latent]
        self.edge_mlp = MLP(hidden_size * 3, hidden_size, hidden_size)
        
        # 2. Node Model: Updates node state based on aggregated messages + its own previous state
        # Input: [Node_Latent, Aggregated_Messages] -> Output: [New_Node_Latent]
        self.node_mlp = MLP(hidden_size * 2, hidden_size, hidden_size)

    def forward(self, x, edge_index, edge_attr):
        """
        x: Node features [Num_Nodes, Hidden_Size]
        edge_index: Graph connectivity [2, Num_Edges]
        edge_attr: Edge features [Num_Edges, Hidden_Size]
        """
        # Save edge_attr for use in the message function
        # self.edge_attr_current = edge_attr # TorchScript doesn't like dynamic attributes well
        
        # 1. Start Message Passing
        # This automatically calls message() -> aggregate() -> update()
        # The result is the NEW Node Features
        new_x = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        
        # 2. Update Edges manually (since propagate returns node updates)
        # We need to access source and target node features again
        # Use simple indexing instead of unpacking to avoid tensor-tuple inference issues
        row = edge_index[0]
        col = edge_index[1]
        
        # x[row] = Source Nodes, x[col] = Target Nodes
        # Note: We use the OLD 'x' here for stability (synchronous update)
        edge_input = torch.cat([x[row], x[col], edge_attr], dim=1)
        new_edge_attr = self.edge_mlp(edge_input)
        
        # Return specific residual connection (Previous State + Change)
        # This helps the model learn dynamics (changes) rather than absolute values
        return x + new_x, edge_attr + new_edge_attr

    def message(self, x_i, x_j, edge_attr):
        """
        Constructs the message sent along each edge.
        x_i: Target Node Features
        x_j: Source Node Features
        edge_attr: Edge Features
        """
        # The message is calculated by the Edge MLP
        # Use local variable edge_attr passed by propagate
        input_features = torch.cat([x_j, x_i, edge_attr], dim=1)
        return self.edge_mlp(input_features)

    def update(self, aggr_out, x):
        """
        Updates the node state after receiving messages.
        aggr_out: Sum of messages
        x: Current Node State
        """
        input_features = torch.cat([x, aggr_out], dim=1)
        return self.node_mlp(input_features)


class PhysicsAdvectionLayer(nn.Module):
    """
    Physics Layer implementing Implicit Upwind 2 (Space) + Backward Euler (Time).
    Replaces Semi-Lagrangian Advection.
    Equation: 2*dx*(T - T_old) + v*dt*(3*T - 4*T_{i-1} + T_{i-2}) = 0
    (Simplified without Heat Loss term, as GNN handles residuals).
    """
    def __init__(self, num_points=10):
        super().__init__()
        self.num_points = num_points
        # Fixed grid points x in [0, 1]
        self.register_buffer('grid', torch.linspace(0, 1, num_points))

    def forward(self, temp_profile, velocity, length, dt):
        """
        temp_profile: [Batch, N] (Current State T_old)
        velocity: [Batch, 1]
        length: [Batch, 1]
        dt: float
        """
        batch_size = temp_profile.size(0)
        num_points = self.num_points
        
        # Calculate dx (Uniform grid assumption)
        # dx = Length / (N-1)
        dx = length / (num_points - 1) # [Batch, 1]
        
        # Courant Number-ish term
        # C = v * dt
        
        # We need to solve for T_new (Implicitly)
        # Since it's Upwind, we can solve by sweeping.
        # But we need to handle batch vectorization.
        
        # Initialize T_new with T_old (guess)
        T_new = temp_profile.clone()
        
        # --- Handle Positive Velocity (Forward Sweep) ---
        # Mask for v >= 0
        mask_pos = (velocity >= 0).squeeze() # [Batch]
        
        if mask_pos.any():
            # Subset for positive velocity
            T_old_pos = temp_profile[mask_pos] # [k, N]
            v_pos = velocity[mask_pos]         # [k, 1]
            dx_pos = dx[mask_pos]              # [k, 1]
            
            # Pre-calculate coefficients
            # Equation: T_i * (2*dx + 3*v*dt) = 2*dx*T_old_i + v*dt*(4*T_{i-1} - T_{i-2})
            # A = 2*dx + 3*v*dt
            # B = v*dt
            # RHS_const = 2*dx*T_old_i
            
            # Note: We ignore heat loss here (k=0) because GNN learns the residual.
            # We strictly implement transport.
            
            A = 2 * dx_pos + 3 * v_pos * dt
            B = v_pos * dt
            
            # Sweep i = 0 to N-1
            # i=0: Boundary condition. We assume T_new[0] = T_old[0] (Dirichlet from previous step)
            # Ideally this comes from upstream node, but we don't have it here.
            # T_new_pos already initialized with T_old_pos, so T_new[0] is set.
            
            # i=1: First order upwind (as per ImplicitUpwind2 code logic for i=1)
            # Code: (4*T_old[1] - T_older[1] + 2*C*T[0]) / (3 + 2*C) -- for BDF2
            # My BDF1: dx*(T - T_old) + v*dt*(T - T_{i-1}) = 0
            # T * (dx + v*dt) = dx*T_old + v*dt*T_{i-1}
            
            # Let's solve iteratively in a list or tensor loop
            # Since N=10 is small, a Python loop over N is fine and differentiable.
            
            # Create a list of tensors for the new profile
            t_steps = [T_old_pos[:, 0]] # i=0 fixed
            
            # i=1 (1st Order Upwind)
            # T1 * (dx + v*dt) = dx*T_old1 + v*dt*T0
            denom_1 = dx_pos + B
            num_1 = dx_pos * T_old_pos[:, 1].unsqueeze(1) + B * t_steps[0].unsqueeze(1)
            t_1 = num_1 / denom_1
            t_steps.append(t_1.squeeze(1))
            
            # i=2 to N-1 (2nd Order Upwind)
            for i in range(2, num_points):
                # T_i * (2*dx + 3*v*dt) = 2*dx*T_old_i + v*dt*(4*T_{i-1} - T_{i-2})
                rhs = 2 * dx_pos * T_old_pos[:, i].unsqueeze(1) + \
                      B * (4 * t_steps[i-1].unsqueeze(1) - t_steps[i-2].unsqueeze(1))
                
                t_i = rhs / A
                t_steps.append(t_i.squeeze(1))
                
            # Stack back
            T_new_pos_stacked = torch.stack(t_steps, dim=1) # [k, N]
            
            # Assign back to main tensor
            T_new[mask_pos] = T_new_pos_stacked

        # --- Handle Negative Velocity (Backward Sweep) ---
        mask_neg = (velocity < 0).squeeze()
        if mask_neg.any():
            T_old_neg = temp_profile[mask_neg]
            v_neg = velocity[mask_neg].abs() # Use absolute v
            dx_neg = dx[mask_neg]
            
            # Coeffs
            A = 2 * dx_neg + 3 * v_neg * dt
            B = v_neg * dt
            
            # Sweep i = N-1 down to 0
            # i=N-1: Boundary (Outlet becomes Inlet). Fixed.
            t_steps = {num_points-1: T_old_neg[:, num_points-1]}
            
            # i=N-2 (1st Order)
            # T_{N-2} * (dx + v*dt) = dx*T_old + v*dt*T_{N-1}
            denom_1 = dx_neg + B
            num_1 = dx_neg * T_old_neg[:, num_points-2].unsqueeze(1) + \
                    B * t_steps[num_points-1].unsqueeze(1)
            t_steps[num_points-2] = num_1.squeeze(1) / denom_1
            
            # i=N-3 down to 0 (2nd Order)
            for i in range(num_points-3, -1, -1):
                # T_i uses T_{i+1} and T_{i+2}
                rhs = 2 * dx_neg * T_old_neg[:, i].unsqueeze(1) + \
                      B * (4 * t_steps[i+1].unsqueeze(1) - t_steps[i+2].unsqueeze(1))
                t_steps[i] = (rhs / A).squeeze(1)
                
            # Stack
            cols = [t_steps[i] for i in range(num_points)]
            T_new_neg_stacked = torch.stack(cols, dim=1)
            T_new[mask_neg] = T_new_neg_stacked
            
        return T_new


class DHN_GNN(nn.Module):
    """
    The full Simulator Model.
    Structure: Physics Backbone (Advection) + GNN Correction (Residual)
    """
    def __init__(self, node_in_dim, edge_in_dim, global_in_dim, hidden_size=64, num_layers=3, output_dim=10):
        super(DHN_GNN, self).__init__()
        
        # Physics Layer
        self.physics_layer = PhysicsAdvectionLayer(num_points=output_dim)
        
        # --- ENCODERS ---
        # Map raw physical numbers to the hidden space
        self.node_encoder = MLP(node_in_dim + global_in_dim, hidden_size, hidden_size)
        self.edge_encoder = MLP(edge_in_dim + global_in_dim, hidden_size, hidden_size)
        
        # --- PROCESSOR ---
        # Stack multiple interaction layers to propagate info across the network
        self.layers = nn.ModuleList([
            InteractionNetworkLayer(hidden_size) for _ in range(num_layers)
        ])
        
        # --- DECODER ---
        # We want to predict the Temperature Profile Residual (Vector)
        self.edge_decoder = MLP(hidden_size, hidden_size, output_dim)

    def forward(self, x, edge_index, edge_attr, u, dt: float=20.0, cached_correction=None):
        """
        x: Raw Node Features
        edge_index: Connectivity
        edge_attr: Raw Edge Features [Num_Edges, 14] 
                   Cols: [Vel, L, D, Ins] + [T_0...T_9]
        u: Global Features
        dt: Timestep size (seconds)
        cached_correction: Optional tensor. If provided, skips GNN part and uses this correction.
        """
        num_nodes = x.size(0)
        num_edges = edge_attr.size(0)
        
        # --- 1. PHYSICS STEP (Advection) ---
        # Extract features
        velocity = edge_attr[:, 0].unsqueeze(1)
        length = edge_attr[:, 1].unsqueeze(1)
        current_profile = edge_attr[:, 4:] # Last 10 columns are T_0...T_9
        
        # Calculate Advected Profile (Baseline)
        dt_tensor = torch.tensor(dt, device=x.device, dtype=x.dtype)
        advected_profile = self.physics_layer(current_profile, velocity, length, dt_tensor)
        
        # Calculate Physics Residual
        physics_residual = advected_profile - current_profile

        # --- 2. GNN STEP (Residual Correction) ---
        if cached_correction is not None:
            # SKIP GNN: Use cached correction
            correction_residual = cached_correction
        else:
            # RUN GNN
            # Broadcast Globals
            u_node = u.repeat(num_nodes, 1)
            u_edge = u.repeat(num_edges, 1)
            
            # Encode
            x_latent = self.node_encoder(torch.cat([x, u_node], dim=1))
            edge_latent = self.edge_encoder(torch.cat([edge_attr, u_edge], dim=1))
            
            # Process
            for layer in self.layers:
                x_latent, edge_latent = layer(x_latent, edge_index, edge_latent)
                
            # Decode Residual
            correction_residual = self.edge_decoder(edge_latent)
        
        # --- 3. COMBINE ---
        # Total Predicted Residual
        total_residual = physics_residual + correction_residual
        
        # Return both total and the correction (so we can cache it)
        return total_residual, correction_residual
