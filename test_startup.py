from env import SpectrumEnvironment, Advanced_ORAN_Agent
import torch
import numpy as np

print("Testing Environment Init...")
env = SpectrumEnvironment(num_towers=100, subcarriers_per_tower=1000)
print("Environment OK.")

print("Testing Agent Init (100k Channels)...")
agent = Advanced_ORAN_Agent(num_channels=100000)
print("Agent OK.")

print("Testing Forward Pass...")
stft = torch.rand(1, 100000, 5)
hist = torch.rand(1, 5, 100000)
q = agent(stft, hist)
print("Forward Pass OK.")

print("Testing Env Step...")
res = env.step(10, 500)
print("Env Step OK.")
print("ALL TESTS PASSED.")
