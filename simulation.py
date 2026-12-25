from random import choice, shuffle

from players import Model, Player
from state import GameState, create_deck

STARTING_HAND_SIZE = 7

def initialize_game(
    model_1: Model,
    model_2: Model,
    starting_hand_size: int = STARTING_HAND_SIZE,
) -> GameState:

    deck = create_deck()
    # shuffle the order of Card objects in the list
    shuffle(deck)

    player_1 = Player(hand=[], model=model_1)
    player_2 = Player(hand=[], model=model_2)

    # Deal cards to both players
    for _ in range(starting_hand_size):
        player_1.hand.append(deck.pop())
        player_2.hand.append(deck.pop())

    # Reveal the first card
    # the discard pile is initially just the top card
    discard_pile = [deck.pop()]

    return GameState(
        deck=deck,
        discard_pile=discard_pile,
        players=(player_1, player_2),
        current_player=choice([0, 1]),
    )


def simulate_game(state: GameState) -> int:
    """Return the winning player's index."""
    raise NotImplementedError
