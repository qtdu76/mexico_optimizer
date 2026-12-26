from abc import ABC, abstractmethod
from random import choice

from scripts.simulation.actions import Action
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
