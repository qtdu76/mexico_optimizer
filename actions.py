from dataclasses import dataclass

from state import Card, GameState

# define two action classes
@dataclass
class PlayCard:
    card: Card


@dataclass
class DrawCard:
    pass


Action = PlayCard | DrawCard


def compute_possible_actions(state: GameState) -> list[Action]:
    """go through all the cards in the hand
    for each one, decide if it can be played or not
    return a list of action objects"""
    actions = []

    # Everything we need
    player = state.active_player
    hand = player.hand
    top_card = state.top_card
    deck = state.deck
    discard_pile = state.discard_pile

    # iterate through the cards in the hand, 
    # and determine if they can be played of not
    for card in hand:

        if ...:
            actions.append(...)

        elif ...:
            actions.append(...)

    return actions

def apply_action(state: GameState, action: Action) -> GameState:
    raise NotImplementedError

def check_winner(state: GameState) -> int | None:
    raise NotImplementedError
