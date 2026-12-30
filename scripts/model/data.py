import torch
from torch import Tensor

from scripts.simulation.actions import Action, DrawCard
from scripts.simulation.history import RoundHistory
from scripts.simulation.state import RANKS, SUITS, Observation


def encode_observation(observation: Observation) -> Tensor:
    """
    take an observation object and encode it.  
    each categorical things is one hot encoded. 
    eg suit, rank. 
    """
    # empty tensor of zeros
    encoded = torch.zeros(75, dtype=torch.float32)
    # creates useful views of that tensor, they share memory
    hand, rank, suit, active_suit, counts = encoded.split([52, 13, 4, 4, 2])

    # Each suit occupies 13 consecutive positions in deck order.
    for card in observation.hand:
        index = SUITS.index(card.suit) * 13 + RANKS.index(card.rank)
        hand[index] = 1

    rank[RANKS.index(observation.top_card.rank)] = 1
    suit[SUITS.index(observation.top_card.suit)] = 1
    active_suit[SUITS.index(observation.active_suit)] = 1
    counts[0] = observation.deck_size / 52
    counts[1] = observation.opponent_card_count / 52

    return encoded


def encode_action(action: Action) -> Tensor:

    encoded = torch.zeros(22, dtype=torch.float32)
    rank, suit, chosen_suit, draw_amount = encoded.split([13, 4, 4, 1])

    if isinstance(action, DrawCard):
        draw_amount[0] = action.amount
    else:
        rank[RANKS.index(action.card.rank)] = 1
        suit[SUITS.index(action.card.suit)] = 1
        if action.chosen_suit is not None:
            chosen_suit[SUITS.index(action.chosen_suit)] = 1

    return encoded


def prepare_batch(
    histories: list[RoundHistory],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    observations = []
    actions = []
    action_counts = []
    chosen_indices = []
    returns = []

    for history in histories:
        for decision in history.decisions:
            candidates = decision.possible_actions
            observations.append(encode_observation(decision.observation))
            actions.extend(encode_action(action) for action in candidates)
            action_counts.append(len(candidates))

            # The index is local to this decision's actions.
            chosen_indices.append(candidates.index(decision.chosen_action))
            returns.append(1 if decision.player_id == history.winner else -1)

    return (
        torch.stack(observations),
        torch.stack(actions),
        torch.tensor(action_counts, dtype=torch.long),
        torch.tensor(chosen_indices, dtype=torch.long),
        torch.tensor(returns, dtype=torch.float32),
    )
