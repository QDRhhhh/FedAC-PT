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
    def __init__(self, num_states=752, num_actions=25, emb_dim=64, hidden_dim=128):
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


def get_behavior_matrix(episodes, num_states=752, num_actions=25):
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
            # r = r * -1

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
            loss = (actor_loss + critic_loss).mean() + entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()

    return model.state_dict()


def get_q_values(model, x):
    dist, value = model(x)
    logits = dist.logits
    advantage = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

    q_values = value.unsqueeze(-1) + advantage
    return q_values


def get_full_q_table(model):
    device = next(model.parameters()).device
    states = torch.arange(model.embedding.num_embeddings, device=device)
    return get_q_values(model, states)


def bootstrap_episodes(episodes, seed=None):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(episodes), size=len(episodes))
    return [episodes[i] for i in idx]


def find_Q_hat(Q_hat_init, local_model, episodes, gamma: float = 0.99,
               max_iters: int = 4, tol: float = 1e-5, batch_size: int = 4096):
    device = next(local_model.parameters()).device
    local_model.eval()

    num_states, num_actions = Q_hat_init.shape
    Q_hat = Q_hat_init.detach().clone().to(device)

    dataset = TrajectoryDataset(episodes)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def flat_index(s, a):
        # s, a: (B,)
        return s * num_actions + a

    for _ in tqdm(range(max_iters)):
        with torch.no_grad():
            sum_targets = torch.zeros(num_states * num_actions, device=device)
            counts = torch.zeros(num_states * num_actions, device=device)

            for s, a, r, ns, d in loader:
                s = s.to(device).view(-1)
                a = a.to(device).view(-1)
                r = r.to(device).view(-1)
                ns = ns.to(device).view(-1)
                d = d.to(device).view(-1)

                dist_next, _ = local_model(ns)
                pi_next = dist_next.probs  # (B, A)

                q_next = (Q_hat[ns] * pi_next).sum(dim=-1)  # (B,)

                target = r + gamma * (1.0 - d) * q_next  # (B,)

                idx = flat_index(s, a)  # (B,)
                sum_targets.index_add_(0, idx, target)
                counts.index_add_(0, idx, torch.ones_like(target))

            new_Q_hat = Q_hat.clone()
            mask = counts > 0
            new_Q_hat_flat = new_Q_hat.view(-1)
            new_Q_hat_flat[mask] = sum_targets[mask] / counts[mask]
            new_Q_hat = new_Q_hat_flat.view(num_states, num_actions)

            max_delta = (new_Q_hat - Q_hat).abs().max().item()
            Q_hat = new_Q_hat
            if max_delta < tol:
                break

    return Q_hat


def fing_J(Q_hat, local_model, episodes) -> float:
    device = next(local_model.parameters()).device
    local_model.eval()

    states_list = []
    for ep in episodes:
        for s, _, _, _, _ in ep:
            if isinstance(s, list):
                s = s[0]
            states_list.append(int(s))
    if len(states_list) == 0:
        return 0.0
    uniq_states = torch.tensor(sorted(set(states_list)), dtype=torch.long, device=device)

    with torch.no_grad():
        dist, _ = local_model(uniq_states)  # π(a|s)
        pi = dist.probs  # (|S_i|, A)
        q_s = Q_hat.to(device)[uniq_states, :]  # (|S_i|, A)
        exp_q = (q_s * pi).sum(dim=-1)
        J = exp_q.mean().item()

    return float(J)


# ===== Federated Training =====
def federated_train(client_files, eval_files, **kwargs):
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
        Js = []
        us = []
        Di_sizes = []
        for path, eval_path in zip(client_files, eval_files):
            with open(path, "r", encoding="utf-8") as f:
                episodes = json.load(f)
            Di_sizes.append(len(episodes))
            local_model = copy.deepcopy(global_model)
            local_state = local_train(local_model, episodes, config)
            local_model.load_state_dict(local_state)
            client_models.append(local_model)
            Q_hat_init = get_full_q_table(global_model)
            J_test = []
            for i in range(0, kwargs["iter_round"]):
                with open(eval_path, "r", encoding="utf-8") as f:
                    episodes2 = json.load(f)
                boot_eps = bootstrap_episodes(episodes2, seed=i)  # 每次不一样
                Q_hat = find_Q_hat(Q_hat_init, local_model, boot_eps)
                J = fing_J(Q_hat, local_model, boot_eps)
                J_test.append(J)
            mean = sum(J_test) / len(J_test)
            variance = sum((x - mean) ** 2 for x in J_test) / len(J_test)  # 总体方差
            Js.append(mean)
            us.append(variance)
        alpha = config.get("alpha", 1.0)
        wmin = config.get("wmin", 1e-3)
        wmax = config.get("wmax", 1.0)

        import math
        num_clients = len(client_models)

        raw_w = [math.exp(alpha * (J - u)) * Di
                 for J, u, Di in zip(Js, us, Di_sizes)]

        sum_raw = sum(raw_w) + 1e-12
        w = [rw / sum_raw for rw in raw_w]

        w = [max(wmin, min(wmax, wi)) for wi in w]
        sum_w = sum(w) + 1e-12
        w = [wi / sum_w for wi in w]

        global_state = copy.deepcopy(client_models[0].state_dict())
        for k in global_state.keys():
            global_state[k] = 0.0 * global_state[k]
            for i in range(num_clients):
                global_state[k] += w[i] * client_models[i].state_dict()[k]

        if rnd <= kwargs["rounds"] - 2:
            global_model.load_state_dict(global_state)
        if rnd == kwargs["rounds"] - 1:
            global_model2.load_state_dict(global_state)

        if rnd == kwargs["rounds"] - 1:
            last_round_clients = client_models

    return [global_model] + last_round_clients + [global_model2]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--output_file", type=str, default='/root/mimic/set1/fd_output.txt', help="output")
    parser.add_argument("--rounds", type=int, required=True, help="Federated training rounds")
    parser.add_argument("--local_epochs", type=int, required=True, help="Local training epochs")
    parser.add_argument("--lr", type=float, required=True, help="Learning rate")
    parser.add_argument("--iter_round", type=int, required=True, help="Iteration rounds for evaluation or aggregation")
    # ======================

    args = parser.parse_args()

    client_files = [
        "output_splits/train_1.json",
        "output_splits/train_2.json",
        "output_splits/train_3.json",
        "output_splits/train_4.json",
        "output_splits/train_5.json",
        "output_splits/train_6.json",
        "output_splits/train_7.json",
        "output_splits/train_8.json",
        "output_splits/train_9.json",
        "output_splits/train_10.json",
    ]
    eval_files = [
        "output_splits/test_1.json",
        "output_splits/test_2.json",
        "output_splits/test_3.json",
        "output_splits/test_4.json",
        "output_splits/test_5.json",
        "output_splits/test_6.json",
        "output_splits/test_7.json",
        "output_splits/test_8.json",
        "output_splits/test_9.json",
        "output_splits/test_10.json",
        "output_splits/evalall.json"
    ]

    set_seed(args.seed)

    model_list = federated_train(
        client_files,
        eval_files,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        lr=args.lr,
        iter_round=args.iter_round,
        hidden_dim=256,
        gamma=0.99,
        value_coef=0.5,
        grad_clip=1.0,
        rho_clip=1.0,
        obs_dim=752,
        act_dim=25,
        emb_dim=64,
        ent_coef=0.01
    )

    res = []
    for model in model_list:
        for file in eval_files:
            phisician_value, model_reward = one_model_eval(model, file)
            res.append(float(model_reward))

    write_data(str(res), filename=args.output_file)

