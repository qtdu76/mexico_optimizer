from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scripts.simulation.players import Player


SUITS = ["hearts", "diamonds", "clubs", "spades"]

RANKS = [
    "2", "3", "4", "5", "6", "7", "8",
    "9", "10", "J", "Q", "K", "A"
]


@dataclass(frozen=True)
class Card:
    rank: str
    suit: str


def create_deck() -> list[Card]:
    return [
        Card(rank, suit)
        for suit in SUITS
        for rank in RANKS
    ]


@dataclass
class Observation:
    """this is derived from the game state, and its only the info
    availalbe to the player. maybe in the future it could be extended
    to the cards that have already passed. like a memory"""
    hand: list[Card]
    top_card: Card
    active_suit: str
    deck_size: int
    opponent_card_count: int
    score: int
    opponent_score: int


@dataclass
class GameState:
    deck: list[Card]
    discard_pile: list[Card]
    players: tuple["Player", "Player"]
    current_player: int
    chosen_suit: str | None = None

    @property
    def active_suit(self) -> str:
        return self.chosen_suit or self.top_card.suit

    @property
    def top_card(self) -> Card:
        return self.discard_pile[-1]

    @property
    def active_player(self) -> "Player":
        return self.players[self.current_player]

    def get_observation(self) -> Observation:
        player = self.active_player
        opponent = self.players[1 - self.current_player]

        return Observation(
            hand=player.hand.copy(),
            top_card=self.top_card,
            active_suit=self.active_suit,
            deck_size=len(self.deck),
            opponent_card_count=len(opponent.hand),
            score=player.score,
            opponent_score=opponent.score,
        )
