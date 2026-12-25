from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from players import Player


SUITS = ["hearts", "diamonds", "clubs", "spades"]

RANKS = [
    "2", "3", "4", "5", "6", "7", "8",
    "9", "10", "J", "Q", "K", "A"
]

@dataclass
class Card:
    rank: str
    suit: str

def create_deck() -> list[Card]:
    """ returns a list of Card objects"""
    return [
        Card(rank, suit)
        for suit in SUITS
        for rank in RANKS
    ]

@dataclass
class GameState:
    deck: list[Card]
    discard_pile: list[Card]
    players: tuple["Player", "Player"]
    current_player: int

    @property
    def top_card(self) -> Card:

        return self.discard_pile[-1]

    @property
    def active_player(self) -> "Player":

        return self.players[self.current_player]
