import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class STGCNBlock(nn.Module):
    """简化版时空图卷积块：时间卷积 ×2 + 空间传播。"""

    def __init__(self, in_channels, out_channels, num_nodes):
        super().__init__()
        self.temporal1 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))
        self.theta = nn.Parameter(torch.FloatTensor(num_nodes, num_nodes))
        nn.init.xavier_uniform_(self.theta)
        self.temporal2 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1))

    def forward(self, x, adjacency_matrix):
        """
        :param x: [B, C_in, N, T]
        :param adjacency_matrix: [N, N] 对称归一化邻接矩阵
        """
        x = F.relu(self.temporal1(x))
        x = x.permute(0, 3, 1, 2)                        # [B, T, C, N]
        x = torch.matmul(x, self.theta * adjacency_matrix)  # 空间传播
        x = x.permute(0, 2, 3, 1)                        # [B, C, N, T]
        x = F.relu(self.temporal2(x))
        return x


class STGCN(nn.Module):
    """双头 STGCN：同时输出排队长度 Q 与到达率 λ。

    双头的作用：物理残差需要 λ，若从 ΔQ 反推会经过不可导的 max()，
    梯度质量差，因此直接监督 λ。
    """

    def __init__(self, num_nodes, num_features, num_timesteps_input, num_timesteps_output):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_timesteps_input = num_timesteps_input
        self.num_timesteps_output = num_timesteps_output

        self.block1 = STGCNBlock(num_features, 32, num_nodes)
        self.block2 = STGCNBlock(32, 64, num_nodes)
        self.head_q = nn.Linear(64 * num_timesteps_input, num_timesteps_output)
        self.head_lam = nn.Linear(64 * num_timesteps_input, num_timesteps_output)

    def forward(self, x, adjacency_matrix):
        """
        :param x: [B, C_in, N, T_in]
        :return: (q, lam)，均为 [B, N, T_out]；lam 经 softplus 保证非负
        """
        x = self.block2(self.block1(x, adjacency_matrix), adjacency_matrix)

        batch_size, channels, num_nodes, timesteps = x.shape
        x = x.permute(0, 2, 1, 3).reshape(batch_size, num_nodes, -1)

        q = self.head_q(x)
        lam = F.softplus(self.head_lam(x))
        return q, lam

    def build_adjacency(self, window_positions=None, sigma=None):
        """构建对称归一化邻接矩阵。

        不能用全 1 矩阵：全连接下每个节点度数相同，归一化后变成常数矩阵，
        图卷积退化为对所有窗口做平均池化，各窗口输出完全相同。

        :param window_positions: [[x, y], ...] 窗口物理坐标；缺省时用环形邻接
        """
        n = self.num_nodes
        adj = torch.zeros(n, n)

        if window_positions is None:
            for i in range(n):
                adj[i, i] = 1.0
                adj[i, (i + 1) % n] = 1.0
                adj[i, (i - 1) % n] = 1.0
        else:
            pos = torch.as_tensor(window_positions, dtype=torch.float32).reshape(-1, 2)
            dist = torch.cdist(pos, pos)
            positive = dist[dist > 0]
            if sigma is None:
                sigma = float(positive.mean()) if positive.numel() else 1.0
            adj = torch.exp(-(dist ** 2) / (2.0 * sigma ** 2 + 1e-8))
            adj.fill_diagonal_(1.0)

        deg = adj.sum(dim=1).clamp(min=1e-8)
        d_inv_sqrt = torch.pow(deg, -0.5)
        return d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)


class CanteenPredictorSTGCN:
    def __init__(self, num_windows=6, model_path="models/stgcn_model.pth", window_positions=None):
        self.num_windows = num_windows
        self.model_path = model_path
        self.model = STGCN(
            num_nodes=num_windows,
            num_features=1,
            num_timesteps_input=12,
            num_timesteps_output=6,
        )
        self.adj = self.model.build_adjacency(window_positions)
        self.is_trained = False

    def load_model(self):
        if not os.path.exists(self.model_path):
            return False
        try:
            self.model.load_state_dict(torch.load(self.model_path, map_location="cpu"))
            self.model.eval()
            self.is_trained = True
            return True
        except Exception:
            self.is_trained = False
            return False

    def predict(self, recent_history):
        """预测未来 6 步的排队长度与到达率。

        :param recent_history: [N, 12] 过去 12 步各窗口排队人数
        :return: (queue [N, 6], arrival_rate [N, 6])
        """
        history = np.asarray(recent_history, dtype=np.float32)

        if not self.is_trained:
            # 持久化回退：未来 = 当前，形状严格保持 [N, 6]
            queue = np.tile(history[:, -1:], (1, 6))
            return queue, np.zeros_like(queue)

        with torch.no_grad():
            x = torch.from_numpy(history).unsqueeze(0).unsqueeze(0)  # [1, 1, N, T]
            q, lam = self.model(x, self.adj)
            return q.squeeze(0).numpy(), lam.squeeze(0).numpy()
