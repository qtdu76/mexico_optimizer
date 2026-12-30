from pathlib import Path

from omegaconf import OmegaConf

from scripts.model.checkpoints import Checkpoint
from scripts.model.models import HumanModel, MLP
from scripts.simulation.actions import DrawCard, compute_possible_actions
from scripts.simulation.actions import apply_action, check_winner, score_hand
from scripts.simulation.simulation import SCORE_LIMIT, STARTING_HAND_SIZE
from scripts.simulation.simulation import deal_round, initialize_game


def main() -> None:
    config = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    checkpoint = Checkpoint(config.checkpoint.storage).load()
    if checkpoint is None:
        raise SystemExit("No best.pt found. Run training first.")

    model = MLP()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    human = HumanModel(model if config.play.analysis else None)
    state = initialize_game(human, model)
    names = ("You", "Model")
    print(f"Mexico | Playing against epoch {checkpoint['epoch']}")

    while True:
        observation = state.get_observation()
        actions = compute_possible_actions(state)
        action = state.active_player.choose_action(observation, actions)
        name = names[state.current_player]
        if isinstance(action, DrawCard):
            print(f"{name}: draw {action.amount}")
        else:
            print(f"{name}: {action.card.rank} of {action.card.suit}")
            if action.chosen_suit:
                print(f"Chosen suit: {action.chosen_suit}")

        apply_action(state, action)
        winner = check_winner(state)
        if winner is None:
            continue

        loser = state.players[1 - winner]
        loser.score += score_hand(loser.hand)
        print(f"Round winner: {names[winner]}")
        print(f"Scores: {state.players[0].score} - {state.players[1].score}")
        if loser.score >= SCORE_LIMIT:
            print(f"Game winner: {names[winner]}")
            break

        state.current_player = winner
        deal_round(state, STARTING_HAND_SIZE)


if __name__ == "__main__":
    main()
