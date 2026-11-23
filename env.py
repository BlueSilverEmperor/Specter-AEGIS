import torch
import torch.nn as nn
import numpy as np
from collections import deque

NUM_TOWERS = 100
SUB_PER_TOWER = 1000
NUM_CHANNELS = NUM_TOWERS * SUB_PER_TOWER

class SpectrumEnvironment:
    def __init__(self, num_towers=NUM_TOWERS, subcarriers_per_tower=SUB_PER_TOWER):
        self.num_towers = num_towers
        self.subcarriers_per_tower = subcarriers_per_tower
        self.num_channels = num_towers * subcarriers_per_tower
        self.state = np.zeros((num_towers, subcarriers_per_tower))
        self.history = deque(maxlen=5)

    def update_spectrum(self, occupancy_p=0.3):
        self.state = np.random.choice([0, 1], size=(self.num_towers, self.subcarriers_per_tower), p=[1-occupancy_p, occupancy_p])
        self.history.append(self.state.copy())
        return self.state

class Spectral_Attention_Orchestrator(nn.Module):
    """
    Tier-4 O-RAN Intelligence: Attention-Augmented Residual D3QN
    - Backbone: 1D Multi-head Attention + Residual sensing
    - Replaces LSTM for faster, more robust parallel pattern matching.
    """
    def __init__(self, num_towers=100, sub_per_tower=1000):
        super(Spectral_Attention_Orchestrator, self).__init__()
        self.towers = num_towers
        self.sub = sub_per_tower
        self.channels = num_towers * sub_per_tower

        # 1. Residual Encoder (Processes 100 Towers x 5 STFT Timesteps)
        self.sensing_res = nn.Sequential(
            nn.Conv1d(in_channels=5, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        # Assuming we process per-tower features first to keep it fast
        # (64 features per tower x 1000 bins in 2D would be too slow, 
        # so we pool each tower down to a 32-dim feature vector)
        self.tower_pool = nn.AdaptiveAvgPool1d(32) 
        
        # 2. Multi-Head Attention (Self-Attention over Towers)
        # Input: [Batch, Towers=100, Features=32]
        self.attention = nn.MultiheadAttention(embed_dim=32, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(32)

        # 3. Dueling 2.0 Decision Head
        fused_dim = 100 * 32 
        self.fc_fused = nn.Linear(fused_dim, 256)
        
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, self.channels)
        )

    def forward(self, stft, history=None):
        # stft: [Batch=1, Channels=100000, Time=5] 
        # We reshape to [Batch, Time=5, Channels=100000]
        batch_size = stft.shape[0]
        x = stft.transpose(1, 2) # [1, 5, 100000]
        
        # Reshape to [Batch*Towers, Time=5, Subcarriers=1000]
        x = x.reshape(batch_size * self.towers, 5, self.sub)
        
        # 1. Per-Tower Residual Encoding
        feat = self.sensing_res(x) # [100, 64 * sub_out]
        # Pool to [100, 32]
        feat = feat.reshape(batch_size * self.towers, 1, -1)
        feat = nn.functional.adaptive_avg_pool1d(feat, 32).squeeze(1) # [100, 32]
        
        # 2. Attention across towers
        feat = feat.reshape(batch_size, self.towers, 32) # [1, 100, 32]
        attn_out, _ = self.attention(feat, feat, feat)
        feat = self.norm(feat + attn_out) # Residual attention
        
        # 3. Decision Head
        x_fused = torch.relu(self.fc_fused(feat.reshape(batch_size, -1)))
        
        v = self.value_stream(x_fused)
        a = self.advantage_stream(x_fused)
        
        q = v + (a - a.mean(dim=1, keepdim=True))
        return q

# Legacy Alias
Advanced_ORAN_Agent = Spectral_Attention_Orchestrator
D3QN = Spectral_Attention_Orchestrator