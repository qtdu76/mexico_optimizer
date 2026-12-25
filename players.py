from dataclasses import dataclass
from typing import Protocol

from actions import Action
from state import Card


@dataclass
class Observation:
    hand: list[Card]
    top_card: Card
    deck_size: int
    opponent_card_count: int


class Model(Protocol):
    def predict(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        ...


@dataclass
class Player:
    hand: list[Card]
    model: Model

    def choose_action(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        return self.model.predict(observation, possible_actions)
