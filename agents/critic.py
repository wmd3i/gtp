import torch
import torch.nn as nn

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, encoder=None):
        super(Critic, self).__init__()
        self.encoder = encoder
        feature_dim = self.encoder.output_dim if self.encoder is not None else state_dim
        if feature_dim is None:
            raise ValueError("state_dim must be provided when encoder is None")

        self.q1_model = nn.Sequential(nn.Linear(feature_dim + action_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, 1))

        self.q2_model = nn.Sequential(nn.Linear(feature_dim + action_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, hidden_dim),
                                      nn.Mish(),
                                      nn.Linear(hidden_dim, 1))

    def encode_state(self, state):
        if self.encoder is None:
            return state
        return self.encoder(state)

    def forward(self, state, action, encoded_state=False):
        if not encoded_state:
            state = self.encode_state(state)
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x), self.q2_model(x)

    def q1(self, state, action, encoded_state=False):
        if not encoded_state:
            state = self.encode_state(state)
        x = torch.cat([state, action], dim=-1)
        return self.q1_model(x)

    def q_min(self, state, action, encoded_state=False):
        q1, q2 = self.forward(state, action, encoded_state=encoded_state)
        return torch.min(q1, q2)

        
