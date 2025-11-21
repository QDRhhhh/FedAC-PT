import json
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
import numpy as np


@torch.no_grad()
def export_policy_matrix(
    model: nn.Module,
    obs_dim=752,
    act_dim=343,
    device=None,
    batch_size=4096,
    save_npy_path="policy_matrix.npy",
    save_csv_path="policy_matrix.csv",
    dtype=np.float32,
):
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    policy = np.empty((obs_dim, act_dim), dtype=dtype)

    start = 0
    while start < obs_dim:
        end = min(start + batch_size, obs_dim)
        s_batch = torch.arange(start, end, dtype=torch.long, device=device)  # [B]
        dist, _ = model(s_batch)            # dist.probs: [B, act_dim], softmax(logits)
        probs = dist.probs.detach().cpu().numpy().astype(dtype, copy=False)
        policy[start:end, :] = probs
        start = end

    row_sums = policy.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-5), "near 1"

    if save_npy_path:
        np.save(save_npy_path, policy)

    if save_csv_path:
        header = ",".join([f"a{a}" for a in range(act_dim)])
        np.savetxt(save_csv_path, policy, delimiter=",", header=header, comments="", fmt="%.8f")

    return policy


class ActorCritic(nn.Module):
    def __init__(self, num_states=752, num_actions=343, emb_dim=64, hidden_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(num_states, emb_dim)
        self.critic = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.actor = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x):
        if x.dim() == 2 and x.size(-1) == 1:
            x = x.squeeze(-1)
        z = self.embedding(x)
        value = self.critic(z).squeeze(-1)
        logits = self.actor(z)
        dist = Categorical(logits=logits)
        return dist, value

def get_behavior_matrix(episodes, num_states=752, num_actions=343):
    counts = np.zeros((num_states, num_actions), dtype=np.float32)
    for episode in episodes:
        for s, a, _, _, _ in episode:
            if isinstance(s, list):  # 兼容 [s] 形式
                s = s[0]
            counts[s, a] += 1.0

    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.zeros_like(counts, dtype=np.float32)
    mask = (row_sums.squeeze(-1) > 0)
    probs[mask] = counts[mask] / row_sums[mask]
    probs[~mask] = 1.0 / num_actions
    return probs


def one_model_eval(model,json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    l = len(data)

    G = []
    for epicode in tqdm(data):
        gamma = 1
        reward = 0
        for item in epicode:
            reward += item[2]*gamma
            gamma *= 0.99
        G.append(reward)
    client_value = sum(G)/len(G)
    matrix1 = get_behavior_matrix(data)
    obs_dim = 752
    act_dim = 343
    emb_dim = 64
    hidden_dim = 256
    policy = export_policy_matrix(
            model,
            obs_dim=obs_dim,
            act_dim=act_dim,
            batch_size=8192,               
            save_npy_path="policy_matrix.npy",
            save_csv_path="policy_matrix.csv",
        )
    W = []
    for epicode in data:
        log_p = 0.0
        for item in epicode:
            s = item[0]
            a = item[1]
            log_p += np.log(policy[s][a]) - np.log(matrix1[s][a])
        W.append(np.exp(log_p))
    model_reward = 0
    w_sum = sum(W)
    for w,g in zip(W,G):
        model_reward += w*g/w_sum
    print(client_value)
    return client_value,model_reward