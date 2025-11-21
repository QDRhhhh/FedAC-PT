import json
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.distributions import Categorical
import numpy as np
from tqdm import tqdm
import sys
import os
import threading
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from evaluation.eval import one_model_eval
import argparse
import random

# 设置固定随机种子，确保模型初始化一致
def set_seed(seed=43):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用GPU
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True  # 让卷积等确定性
    torch.backends.cudnn.benchmark = False     # 禁用自动优化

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


# ===== Dataset & Helper =====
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


# ===== Client Local Training =====
def local_train(model, episodes, config):
    device = config["device"]
    model = copy.deepcopy(model).to(device)
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    tran_matrix = get_behavior_matrix(episodes, num_actions=config["act_dim"])
    dataset = TrajectoryDataset(episodes)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

    for _ in tqdm(range(config["local_epochs"])):
        for s, a, r, ns, d in loader:
            s, a, r, ns, d = s.to(device), a.to(device), r.to(device), ns.to(device), d.to(device)

            dist, v = model(s)
            logp_a = dist.log_prob(a)
            pi_a = dist.probs.gather(1, a.view(-1, 1)).squeeze(1)
            beta_val = tran_matrix[s.cpu().numpy(), a.cpu().numpy()]
            beta_a = torch.tensor(beta_val, dtype=torch.float32, device=device)

            rho = (pi_a + 1e-8) / (beta_a + 1e-8)
            rho = torch.clamp(rho, max=config["rho_clip"])

            with torch.no_grad():
                _, v_next = model(ns)
                target = r + config["gamma"] * (1.0 - d) * v_next
                advantage = target - v

            actor_loss = -(rho.detach() * advantage.detach() * logp_a)
            critic_loss = config["value_coef"] * rho.detach() * (target.detach() - v).pow(2)

            entropy_loss = -config['ent_coef'] * dist.entropy().mean()
            loss = (actor_loss + critic_loss).mean()+entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()

    return model.state_dict()


# ===== Federated Training =====
def federated_train(client_files, **kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "device": device,
        "lr": kwargs["lr"],
        "local_epochs": kwargs["local_epochs"],
        "gamma": kwargs["gamma"],
        "value_coef": kwargs["value_coef"],
        "grad_clip": kwargs["grad_clip"],
        "rho_clip": kwargs["rho_clip"],
        "obs_dim": kwargs["obs_dim"],
        "act_dim": kwargs["act_dim"],
        "batch_size": 512,
        "ent_coef": kwargs['ent_coef']
    }

    # 初始化全局模型
    global_model = ActorCritic(
        num_states=kwargs["obs_dim"],
        num_actions=kwargs["act_dim"],
        emb_dim=kwargs["emb_dim"],
        hidden_dim=kwargs["hidden_dim"]
    ).to(device)
    global_model2 = ActorCritic(
        num_states=kwargs["obs_dim"],
        num_actions=kwargs["act_dim"],
        emb_dim=kwargs["emb_dim"],
        hidden_dim=kwargs["hidden_dim"]
    ).to(device)
    last_round_clients = []

    for rnd in range(kwargs["rounds"]):
        print(f"\n--- Federated Round {rnd + 1} ---")
        client_models = []

        for path in client_files:
            with open(path, "r", encoding="utf-8") as f:
                episodes = json.load(f)

            local_model = copy.deepcopy(global_model)
            local_state = local_train(local_model, episodes, config)
            local_model.load_state_dict(local_state)
            client_models.append(local_model)

        global_state = copy.deepcopy(client_models[0].state_dict())
        for key in global_state:
            for i in range(1, len(client_models)):
                global_state[key] += client_models[i].state_dict()[key]
            global_state[key] = global_state[key] / len(client_models)
        if rnd<=kwargs["rounds"]-2:
            global_model.load_state_dict(global_state)
        if rnd==kwargs["rounds"]-1:
            global_model2.load_state_dict(global_state)

        # 保存最后一轮的本地模型
        if rnd == kwargs["rounds"] - 1:
            last_round_clients = client_models

    return [global_model] + last_round_clients + [global_model2]



# ===== Run Federated Training =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--output_file", type=str, default='', help="output")
    parser.add_argument("--rounds", type=int, required=True, help="Federated training rounds")
    parser.add_argument("--local_epochs", type=int, required=True, help="Local epochs per client")
    parser.add_argument("--lr", type=float, required=True, help="Learning rate")
    # =====================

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

    set_seed(args.seed)

    model_list = federated_train(
        client_files,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        lr=args.lr,
        hidden_dim=256,
        gamma=0.99,
        value_coef=0.5,
        grad_clip=1.0,
        rho_clip=1.0,
        obs_dim=752,
        act_dim=343,
        emb_dim=64,
        ent_coef=0.01
    )

    res = []
    for model in model_list:
        for file in eval_files[-1:]:
            phisician_value, model_reward = one_model_eval(model, file)
            res.append(float(model_reward))

    write_data(str(res), filename=args.output_file)
