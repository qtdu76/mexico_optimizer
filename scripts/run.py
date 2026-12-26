import logging
from pathlib import Path

from omegaconf import OmegaConf

from scripts.model.models import RandomModel
from scripts.simulation.simulation import initialize_game, simulate_game

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    config = OmegaConf.load(Path(__file__).with_name("config.yaml"))

    if config.save:
        from scripts.simulation.storage import save_game

    model_1 = RandomModel()
    model_2 = RandomModel()

    record_history = config.record or config.save

    for _ in range(config.games):
        state = initialize_game(model_1, model_2)
        history = simulate_game(state, record_history=record_history)

        logger.info("Player %s wins", history.winner + 1)
        logger.info("Scores: %s - %s", *history.scores)

        if config.record:
            decisions = sum(len(r.decisions) for r in history.rounds)
            logger.info(
                "Recorded %s rounds, %s decisions", len(history.rounds), decisions
            )

        if config.save:
            game_id = save_game(history)
            logger.info("Saved game %s", game_id)


if __name__ == "__main__":
    main()
