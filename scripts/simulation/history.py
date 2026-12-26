from dataclasses import dataclass

from scripts.simulation.actions import Action
from scripts.simulation.state import Card, Observation


@dataclass
class Decision:
    player_id: int
    observation: Observation
    possible_actions: list[Action]
    chosen_action: Action


@dataclass
class RoundResult:
    winner: int
    points: int


@dataclass
class RoundHistory(RoundResult):
    initial_hands: tuple[list[Card], list[Card]]
    initial_deck: list[Card]
    initial_top_card: Card
    starting_player: int
    starting_scores: tuple[int, int]
    decisions: list[Decision]
    reshuffles: list[list[Card]]


@dataclass
class GameHistory:
    rounds: list[RoundHistory]
    winner: int
    scores: tuple[int, int]
    model_1: str
    model_2: str
