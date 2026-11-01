import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class STGCNBlock(nn.Module):
    """
    Simplified Spatio-Temporal Graph Convolutional Block
    """
    def __init__(self, in_channels, spatial_channels, out_channels, num_nodes):
        super(STGCNBlock, self).__init__()
        self.temporal1 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))
        self.theta = nn.Parameter(torch.FloatTensor(num_nodes, num_nodes))
        nn.init.xavier_uniform_(self.theta)
        self.temporal2 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))
        self.batch_norm = nn.BatchNorm2d(num_nodes)

    def forward(self, x, adjacency_matrix):
        """
        :param x: [batch_size, in_channels, num_nodes, time_steps]
        :param adjacency_matrix: [num_nodes, num_nodes]
        """
        # Temporal Convolution 1
        x = self.temporal1(x)
        x = F.relu(x)
        
        # Spatial Graph Convolution (Simplified)
        # x: [B, C, N, T] -> [B, T, C, N]
        x = x.permute(0, 3, 1, 2)
        # Apply learnable spatial weights + adjacency matrix
        support = torch.matmul(x, self.theta * adjacency_matrix)
        x = support.permute(0, 2, 3, 1) # [B, C, N, T]
        
        # Temporal Convolution 2
        x = self.temporal2(x)
        x = F.relu(x)
        
        return x

class STGCN(nn.Module):
    def __init__(self, num_nodes, num_features, num_timesteps_input, num_timesteps_output):
        """
        :param num_nodes: Number of canteen windows.
        :param num_features: Number of features per node (e.g., current queue length).
        :param num_timesteps_input: Past time steps.
        :param num_timesteps_output: Future time steps to predict.
        """
        super(STGCN, self).__init__()
        self.block1 = STGCNBlock(in_channels=num_features, spatial_channels=16, out_channels=32, num_nodes=num_nodes)
        self.block2 = STGCNBlock(in_channels=32, spatial_channels=16, out_channels=64, num_nodes=num_nodes)
        self.fully_connected = nn.Linear(64 * num_timesteps_input, num_timesteps_output)

    def forward(self, x, adjacency_matrix):
        """
        :param x: [batch_size, num_features, num_nodes, num_timesteps_input]
        """
        x = self.block1(x, adjacency_matrix)
        x = self.block2(x, adjacency_matrix)
        
        # [B, C, N, T] -> [B, N, C*T]
        batch_size, channels, num_nodes, timesteps = x.shape
        x = x.permute(0, 2, 1, 3).reshape(batch_size, num_nodes, -1)
        
        x = self.fully_connected(x) # [B, N, T_out]
        return x

class CanteenPredictorSTGCN:
    def __init__(self, num_windows=3, model_path="models/stgcn_model.pth"):
        self.num_windows = num_windows
        self.model_path = model_path
        # Simple adjacency matrix where all windows are connected (clique)
        self.adj = torch.ones((num_windows, num_windows))
        self.model = STGCN(num_nodes=num_windows, num_features=1, num_timesteps_input=12, num_timesteps_output=6)
        self.is_trained = False
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model.load_state_dict(torch.load(self.model_path))
                self.is_trained = True
                self.model.eval()
            except Exception:
                self.is_trained = False

    def predict(self, recent_history):
        """
        :param recent_history: List of recent queue lengths for all windows.
                               Shape: [num_windows, 12] (e.g., last 2 hours if 10 min interval)
        """
        if not self.is_trained:
            # Fallback: Simple persistence model (future = current)
            return recent_history[:, -1].repeat(6, 1).T.numpy()
            
        with torch.no_grad():
            # [N, T] -> [1, 1, N, T]
            x = torch.FloatTensor(recent_history).unsqueeze(0).unsqueeze(0)
            prediction = self.model(x, self.adj)
            return prediction.squeeze(0).numpy()

import os
