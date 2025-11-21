import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.distributions import Categorical
from tqdm import tqdm
import numpy as np

import sys
import os
import threading
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.eval import one_model_eval

import numpy as np
import torch
import argparse
import random

def set_seed(seed=43):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_write_lock = threading.Lock()

def write_data(text, filename="output.txt"):
    with _write_lock:
        with open(filename, "a", encoding='utf-8') as f:
            f.write(text + "\n")

# ===== Model =====
class ActorCritic(nn.Module):
    def __init__(self, num_states=752, num_actions=343, emb_dim=64, hidden_dim=128):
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

# ===== Behavior Matrix =====
def get_behavior_matrix(episodes, num_states=752, num_actions=343):
    counts = np.zeros((num_states, num_actions), dtype=np.float32)
    for episode in episodes:
        for s, a, _, _, _ in episode:
            if isinstance(s, list):
                s = s[0]
            counts[s, a] += 1.0
    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.zeros_like(counts)
    mask = (row_sums.squeeze(-1) > 0)
    probs[mask] = counts[mask] / row_sums[mask]
    probs[~mask] = 1.0 / num_actions
    return probs

# ===== Dataset =====
class TrajectoryDataset(Dataset):
    def __init__(self, episodes):
        self.data = []
        for ep in episodes:
            self.data.extend(ep)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        s, a, r, ns, d = self.data[idx]
        if isinstance(s, list):
            s = s[0]
        return (
            torch.tensor(s, dtype=torch.long),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(ns, dtype=torch.long),
            torch.tensor(float(d), dtype=torch.float32),
        )

# ===== Training =====
def train(
    lr=1e-3, hidden_dim=256, gamma=0.99,
    value_coef=0.5, ent_coef=0.01, grad_clip=1.0,
    batch_size=512, epochs=9,train_file=None
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obs_dim = 752
    act_dim = 343
    rho_clip = 1.0
    is_eps = 1e-8
    c_clip = 1.0

    model = ActorCritic(obs_dim, act_dim, emb_dim=64, hidden_dim=hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Load data
    with open(train_file, "r", encoding="utf-8") as f:
        episodes = json.load(f)

    tran_matrix = get_behavior_matrix(episodes,num_actions=act_dim)
    dataset = TrajectoryDataset(episodes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    for epoch in range(epochs):
        total_loss = 0.0
        for s, a, r, ns, d in tqdm(loader, desc=f"Epoch {epoch+1}"):
            s, a, r, ns, d = s.to(device), a.to(device), r.to(device), ns.to(device), d.to(device)
            dist, v = model(s)
            logp_a = dist.log_prob(a)
            pi_a = dist.probs.gather(1, a.view(-1, 1)).squeeze(1)

            beta_a_val = tran_matrix[s.cpu().numpy(), a.cpu().numpy()]
            beta_a = torch.tensor(beta_a_val, dtype=torch.float32, device=device)

            rho = (pi_a + is_eps) / (beta_a + is_eps)
            rho = torch.clamp(rho, max=rho_clip)

            with torch.no_grad():
                _, v_next = model(ns)
                target = r + gamma * (1.0 - d) * v_next
                advantage = target - v

            actor_loss = -(rho.detach() * advantage.detach()*logp_a)
            critic_loss = value_coef * rho.detach() * ((target.detach() - v).pow(2))

            entropy_loss = -ent_coef * dist.entropy().mean()
            loss = (actor_loss + critic_loss).mean()+entropy_loss

            optimizer.zero_grad()
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}: avg_loss = {total_loss / len(loader):.4f}")

    return model

# ===== Run Training =====
# ===== Run Training =====
if __name__ == "__main__":
    models = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=43, help="Random seed for reproducibility")
    parser.add_argument("--output_file", type=str, default='', help="output")
    parser.add_argument("--lr", type=float, required=True, help="Learning rate")
    parser.add_argument("--epochs", type=int, required=True, help="Training epochs")
    # =================================================

    args = parser.parse_args()

    client_files = [
        "data/train_1.json",
        "data/train_2.json",
        "data/train_3.json",
        "data/train_4.json",
        "data/train_5.json",
        "data/train_6.json",
        "data/train_7.json",
        "data/train_8.json",
        "data/train_9.json",
        "data/train_10.json",
    ]
    eval_files = [
        "data/test_1.json",
        "data/test_2.json",
        "data/test_3.json",
        "data/test_4.json",
        "data/test_5.json",
        "data/test_6.json",
        "data/test_7.json",
        "data/test_8.json",
        "data/test_9.json",
        "data/test_10.json",
        "data/evalall.json"
    ]

    for file in client_files:
        set_seed(args.seed)
        model = train(
            lr=args.lr,
            epochs=args.epochs,
            train_file=file
        )
        models.append(model)

    res = []
    for model in models:
        for file in eval_files:
            phisician_value, model_reward = one_model_eval(model, file)
            res.append(float(model_reward))

    write_data(str(res), filename=args.output_file)
