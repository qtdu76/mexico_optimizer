import logging
from random import choice, shuffle

from scripts.simulation.actions import apply_action, check_winner, compute_possible_actions
from scripts.simulation.actions import score_hand
from scripts.simulation.history import Decision, GameHistory, RoundHistory, RoundResult
from scripts.model.models import Model, RandomModel
from scripts.simulation.players import Player
from scripts.simulation.state import Card, GameState, create_deck

logger = logging.getLogger(__name__)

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


def simulate_round(state: GameState, record_history: bool = True) -> RoundResult:
    if record_history:
        first, second = state.players
        initial_hands = (first.hand.copy(), second.hand.copy())
        initial_deck = state.deck.copy()
        initial_top_card = state.top_card
        starting_player = state.current_player
        starting_scores = (first.score, second.score)
    decisions: list[Decision] = []
    reshuffles: list[list[Card]] = []

    while True:
        player = state.active_player
        observation = state.get_observation()

        actions = compute_possible_actions(state)
        action = player.choose_action(observation, actions)
        if record_history:
            decision = Decision(state.current_player, observation, actions, action)
            decisions.append(decision)
        apply_action(state, action, reshuffles if record_history else None)

        winner = check_winner(state)
        if winner is not None:
            break

    loser = state.players[1 - winner]
    points = score_hand(loser.hand)
    if not record_history:
        return RoundResult(winner, points)

    return RoundHistory(
        initial_hands=initial_hands,
        initial_deck=initial_deck,
        initial_top_card=initial_top_card,
        starting_player=starting_player,
        starting_scores=starting_scores,
        decisions=decisions,
        reshuffles=reshuffles,
        winner=winner,
        points=points,
    )


def simulate_game(state: GameState, record_history: bool = True) -> GameHistory:
    rounds: list[RoundHistory] = []
    starting_hand_size = len(state.players[0].hand)

    while True:
        result = simulate_round(state, record_history)
        if isinstance(result, RoundHistory):
            rounds.append(result)
        loser = state.players[1 - result.winner]
        loser.score += result.points

        if loser.score >= SCORE_LIMIT:
            scores = (state.players[0].score, state.players[1].score)
            return GameHistory(
                rounds=rounds,
                winner=result.winner,
                scores=scores,
                model_1=type(state.players[0].model).__name__,
                model_2=type(state.players[1].model).__name__,
            )

        state.current_player = result.winner
        deal_round(state, starting_hand_size)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    game = initialize_game(RandomModel(), RandomModel())
    history = simulate_game(game)
    logger.info("Player %s wins", history.winner + 1)
    logger.info("Scores: %s - %s", *history.scores)
