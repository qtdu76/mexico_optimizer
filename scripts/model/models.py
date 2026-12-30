from abc import ABC, abstractmethod
from random import choice

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from scripts.model.data import encode_action, encode_observation
from scripts.simulation.actions import Action, DrawCard, PlayCard
from scripts.simulation.state import Observation


class Model(ABC):
    @abstractmethod
    def predict(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        ...


class RandomModel(Model):
    def predict(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        return choice(possible_actions)


class SimpleModel(Model):
    """Play a random available card. Only draw when forced."""

    def predict(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        plays = [action for action in possible_actions if isinstance(action, PlayCard)]
        return choice(plays or possible_actions)


class MLP(nn.Module, Model):
    def __init__(self) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(75, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.scorer = nn.Sequential(
            nn.Linear(64 + 22, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        observation: Tensor,
        actions: Tensor,
        action_counts: Tensor | None = None,
    ) -> Tensor:
        embeddings = self.encoder(observation)
        if action_counts is None:
            embeddings = embeddings.expand(len(actions), -1)
        else:
            embeddings = embeddings.repeat_interleave(action_counts, dim=0)

        inputs = torch.cat([embeddings, actions], dim=1)
        return self.scorer(inputs).squeeze(-1)

    def get_policy(
        self,
        observation: Observation,
        actions: list[Action],
    ) -> Categorical:
        device = next(self.parameters()).device
        obs = encode_observation(observation).to(device)
        candidates = torch.stack([encode_action(a) for a in actions])
        logits = self(obs, candidates.to(device))
        return Categorical(logits=logits)

    @torch.no_grad()
    def predict(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        policy = self.get_policy(observation, possible_actions)
        index = policy.sample().item()
        return possible_actions[index]


class HumanModel(Model):
    def __init__(self, advisor: MLP | None = None) -> None:
        self.advisor = advisor

    @torch.no_grad()
    def predict(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        top = observation.top_card
        print(f"\nYou: {observation.score} | Opponent: {observation.opponent_score}")
        print(f"Top: {top.rank} of {top.suit} | Active: {observation.active_suit}")
        print(f"Deck: {observation.deck_size} | "
              f"Opponent cards: {observation.opponent_card_count}")
        print("Hand:", ", ".join(f"{c.rank} of {c.suit}" for c in observation.hand))

        if self.advisor:
            policy = self.advisor.get_policy(observation, possible_actions)
            print("Percentages show how often the model would choose each move.")

        for index, action in enumerate(possible_actions):
            if isinstance(action, DrawCard):
                label = f"Draw {action.amount}"
            else:
                label = f"Play {action.card.rank} of {action.card.suit}"
                if action.chosen_suit:
                    label += f" → {action.chosen_suit}"
            if self.advisor:
                label += f" ({policy.probs[index]:.1%})"
            print(f"{index + 1}. {label}")

        while True:
            answer = input("Move number (q to quit): ").strip()
            if answer.lower() == "q":
                raise SystemExit
            if answer.isdecimal() and 1 <= int(answer) <= len(possible_actions):
                return possible_actions[int(answer) - 1]
