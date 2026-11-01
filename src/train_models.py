import numpy as np
import pandas as pd
import sys
import os
import torch

# Add src to python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.calibration import Calibrator
from src.stgcn import CanteenPredictorSTGCN, STGCN

def train_calibration_model():
    print("Training Calibration Model...")
    calibrator = Calibrator()
    # Mock data: AI slightly undercounts (e.g., ground truth is ~1.2x AI count + small bias)
    ai_counts = np.random.randint(0, 20, 100)
    manual_counts = (ai_counts * 1.15 + 0.5 + np.random.normal(0, 0.5, 100)).astype(int)
    manual_counts = np.maximum(0, manual_counts)
    
    calibrator.train(ai_counts, manual_counts)
    print(f"Calibration model trained and saved. Factor ~ {calibrator.model.coef_[0]:.2f}")

def train_stgcn_model():
    print("Training STGCN Model (Mock)...")
    num_windows = 6
    num_timesteps_input = 12
    num_timesteps_output = 6
    
    predictor = CanteenPredictorSTGCN(num_windows=num_windows)
    model = predictor.model
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    
    # Generate mock time series data [Batch, Channels, Nodes, Timesteps]
    # Batch size 32
    x_train = torch.randn(32, 1, num_windows, num_timesteps_input)
    y_train = torch.randn(32, num_windows, num_timesteps_output)
    
    model.train()
    for epoch in range(10):
        optimizer.zero_grad()
        output = model(x_train, predictor.adj)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 2 == 0:
            print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
            
    # Save the model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), predictor.model_path)
    print(f"STGCN model trained and saved to {predictor.model_path}")

if __name__ == "__main__":
    train_calibration_model()
    train_stgcn_model()
