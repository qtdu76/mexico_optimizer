from dataclasses import dataclass

from scripts.actions import Action
from scripts.model.models import Model
from scripts.state import Card, Observation


@dataclass
class Player:
    hand: list[Card]
    model: Model
    score: int = 0

    def choose_action(
        self,
        observation: Observation,
        possible_actions: list[Action],
    ) -> Action:
        return self.model.predict(observation, possible_actions)
