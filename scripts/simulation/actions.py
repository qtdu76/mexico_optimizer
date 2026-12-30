from dataclasses import dataclass
from random import shuffle

from scripts.simulation.state import Card, GameState, SUITS


@dataclass(frozen=True)
class PlayCard:
    card: Card
    chosen_suit: str | None = None


@dataclass(frozen=True)
class DrawCard:     
    amount: int = 1


Action = PlayCard | DrawCard


def compute_possible_actions(state: GameState) -> list[Action]:
    actions: list[Action] = []
    top_card = state.top_card

    for card in state.active_player.hand:
        if card.rank == "A":
            if top_card.rank != "2":
                for suit in SUITS:
                    actions.append(PlayCard(card, suit))

        elif card.rank == top_card.rank or card.suit == state.active_suit:
            actions.append(PlayCard(card))

    # Drawing is optional even when a card matches.
    if top_card.rank == "2":
        amount = 5 if top_card.suit == "spades" else 2
        actions.append(DrawCard(amount))
    else:
        actions.append(DrawCard())

    return actions


def apply_action(
    state: GameState,
    action: Action,
    reshuffles: list[list[Card]] | None = None,
) -> GameState:
    if action not in compute_possible_actions(state):
        raise ValueError("Action unavailable for this turn")

    player = state.active_player
    opponent = 1 - state.current_player

    if isinstance(action, PlayCard):
        card = action.card
        player.hand.remove(card)
        state.discard_pile.append(card)
        state.chosen_suit = action.chosen_suit

        if card.rank == "8":
            return state

        if card.rank != "2":
            state.current_player = opponent
            return state

        # The opponent draws and skips their turn.
        recipient = state.players[opponent]
        amount = 5 if card.suit == "spades" else 2
    else:
        recipient = player
        amount = action.amount
        state.current_player = opponent

    for _ in range(amount):
        if not state.deck:
            state.deck = state.discard_pile[:-1]
            state.discard_pile = [state.top_card]
            if not state.deck:
                break

            shuffle(state.deck)
            if reshuffles is not None:
                reshuffles.append(state.deck.copy())

        recipient.hand.append(state.deck.pop())

    return state


def check_winner(state: GameState) -> int | None:
    if state.top_card.rank in ("2", "8"):
        return None

    for index, player in enumerate(state.players):
        if not player.hand:
            return index

    return None


def score_hand(hand: list[Card]) -> int:
    points = 0

    for card in hand:
        if card.rank == "2" and card.suit == "spades":
            points += 20
        elif card.rank == "A":
            points += 11
        elif card.rank in ("J", "Q", "K"):
            points += 10
        else:
            points += int(card.rank)

    return points
