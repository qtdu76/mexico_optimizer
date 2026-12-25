from random import choice, shuffle

from actions import apply_action, check_winner, compute_possible_actions
from actions import score_hand
from models import Model, RandomModel
from players import Player
from state import GameState, create_deck

STARTING_HAND_SIZE = 7
SCORE_LIMIT = 100


def initialize_game(
    model_1: Model,
    model_2: Model,
    starting_hand_size: int = STARTING_HAND_SIZE,
) -> GameState:
    players = (Player([], model_1), Player([], model_2))
    state = GameState([], [], players, choice([0, 1]))
    deal_round(state, starting_hand_size)
    return state


def deal_round(state: GameState, starting_hand_size: int) -> None:
    state.deck = create_deck()
    shuffle(state.deck)

    for player in state.players:
        player.hand.clear()

    for _ in range(starting_hand_size):
        for player in state.players:
            player.hand.append(state.deck.pop())

    while state.deck[-1].rank in ("2", "8", "A"):
        shuffle(state.deck)

    state.chosen_suit = None
    state.discard_pile = [state.deck.pop()]


def simulate_round(state: GameState) -> int:
    while True:
        player = state.active_player
        observation = state.get_observation()

        actions = compute_possible_actions(state)
        action = player.choose_action(observation, actions)
        apply_action(state, action)

        winner = check_winner(state)
        if winner is not None:
            return winner


def simulate_game(state: GameState) -> int:
    """Play until a player reaches 100 points. Return the winner's index."""
    starting_hand_size = len(state.players[0].hand)

    while True:
        winner = simulate_round(state)
        loser = state.players[1 - winner]
        loser.score += score_hand(loser.hand)

        if loser.score >= SCORE_LIMIT:
            return winner

        state.current_player = winner
        deal_round(state, starting_hand_size)


if __name__ == "__main__":
    game = initialize_game(RandomModel(), RandomModel())
    winner = simulate_game(game)
    print(f"Player {winner + 1} wins")
    print(f"Scores: {game.players[0].score} - {game.players[1].score}")
