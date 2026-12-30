import logging
from pathlib import Path

from omegaconf import OmegaConf

from scripts.model.checkpoints import Checkpoint
from scripts.model.models import MLP, Model, RandomModel, SimpleModel
from scripts.simulation.simulation import initialize_game, simulate_round

logger = logging.getLogger(__name__)


OPPONENTS = {"random": RandomModel, "simple": SimpleModel}


def evaluate(model: Model, rounds: int, opponent: str = "random") -> dict:
    opponent_model = OPPONENTS[opponent]()
    wins = 0
    cards_left = 0
    points_conceded = 0
    decisions = 0

    for index in range(rounds):
        state = initialize_game(model, opponent_model)
        state.current_player = index % 2
        result = simulate_round(state)
        decisions += len(result.decisions)

        if result.winner == 0:
            wins += 1
        else:
            cards_left += len(state.players[0].hand)
            points_conceded += result.points

    losses = rounds - wins
    return {
        "win_rate": wins / rounds,
        "eval_round_length": decisions / rounds,
        "cards_per_loss": cards_left / losses if losses else None,
        "points_per_round_conceded": points_conceded / rounds,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    checkpoint = Checkpoint(config.checkpoint.storage).load()
    if checkpoint is None:
        raise SystemExit("No best.pt found. Run training first.")

    model = MLP()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    opponent = config.evaluation.opponent
    logger.info("Checkpoint epoch %s vs %s", checkpoint["epoch"], opponent)
    metrics = evaluate(model, config.evaluation.rounds, opponent)
    for name, value in metrics.items():
        logger.info("%s: %s", name, value)


if __name__ == "__main__":
    main()
