import csv
import logging
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.distributions import Categorical
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Adam

from scripts.evaluate import evaluate
from scripts.model.checkpoints import Checkpoint
from scripts.model.data import prepare_batch
from scripts.model.models import MLP
from scripts.simulation.simulation import initialize_game, simulate_round

logger = logging.getLogger(__name__)


def compute_loss(model: MLP, batch: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
    observations, actions, counts, indices, returns = batch
    logits = model(observations, actions, counts)

    # Each decision has its own distribution. Only pad the final logits.
    groups = logits.split(counts.tolist())
    scores = pad_sequence(groups, batch_first=True, padding_value=-torch.inf)
    policy = Categorical(logits=scores)
    loss = -(policy.log_prob(indices) * returns).mean()
    return loss, policy.entropy().mean().detach()


def train_one_epoch(model: MLP, optimizer: Adam, config: DictConfig) -> dict:
    start = perf_counter()
    device = next(model.parameters()).device

    # Single decisions run on CPU. Only training batches use the accelerator.
    policy = model if device.type == "cpu" else deepcopy(model).cpu()
    histories = []
    for _ in range(config.rounds_per_epoch):
        state = initialize_game(policy, policy)
        histories.append(simulate_round(state))

    simulated = perf_counter()
    observations, actions, counts, indices, returns = prepare_batch(histories)
    total = len(returns)
    action_start = 0
    loss_sum = 0.0
    entropy_sum = 0.0
    optimizer.zero_grad()

    for start_index in range(0, total, config.batch_size):
        rows = slice(start_index, start_index + config.batch_size)
        sizes = counts[rows]
        action_end = action_start + int(sizes.sum())
        batch = (
            observations[rows].to(device),
            actions[action_start:action_end].to(device),
            sizes.to(device),
            indices[rows].to(device),
            returns[rows].to(device),
        )
        action_start = action_end

        # Weight the final, possibly smaller, minibatch by its actual size.
        loss, entropy = compute_loss(model, batch)
        weight = len(sizes) / total
        (loss * weight).backward()
        loss_sum += loss.item() * weight
        entropy_sum += entropy.item() * weight

    optimizer.step()
    return {
        "loss": loss_sum,
        "entropy": entropy_sum,
        "round_length": total / len(histories),
        "decisions_per_second": total / (simulated - start),
        "simulation_seconds": simulated - start,
        "training_seconds": perf_counter() - simulated,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    training = config.training
    opponent = config.evaluation.opponent
    rounds = config.evaluation.rounds
    device = training.device
    if device == "auto":
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"

    logger.info("Training on %s", device)
    model = MLP().to(device)
    optimizer = Adam(model.parameters(), lr=training.learning_rate)
    checkpoint = Checkpoint(config.checkpoint.storage)
    best = checkpoint.load()
    best_rate = -1.0
    start_epoch = 1
    if best:
        model.load_state_dict(best["model"])
        optimizer.load_state_dict(best["optimizer"])
        best_rate = best["win_rate"]
        # Older checkpoints were evaluated against RandomModel.
        previous = best["config"]["evaluation"]
        if previous.get("opponent", "random") != opponent or previous["rounds"] != rounds:
            baseline = evaluate(deepcopy(model).cpu().eval(), rounds, opponent)
            best_rate = baseline["win_rate"]
        start_epoch = best["epoch"] + 1
        optimizer.param_groups[0]["lr"] = training.learning_rate
        logger.info(
            "Resuming epoch %s (%.1f%% vs %s)", best["epoch"], best_rate * 100, opponent
        )

    stale = 0
    path = Path("metrics.csv")
    last_epoch = start_epoch + training.epochs - 1
    for epoch in range(start_epoch, last_epoch + 1):
        metrics = train_one_epoch(model, optimizer, training)
        logger.info(
            "Epoch %s | loss %.5f | entropy %.3f | %.0f decisions/s",
            epoch, metrics["loss"], metrics["entropy"],
            metrics["decisions_per_second"],
        )

        elapsed = epoch - start_epoch + 1
        if elapsed % config.evaluation.every == 0 or epoch == last_epoch:
            evaluation_model = deepcopy(model).cpu().eval()
            metrics.update(evaluate(evaluation_model, rounds, opponent))
            rate = metrics["win_rate"]
            logger.info("Win rate vs %s: %.1f%%", opponent, rate * 100)

            if rate > best_rate:
                checkpoint.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": OmegaConf.to_container(config),
                    "win_rate": rate,
                })
                best_rate = rate
                stale = 0
                logger.info("Saved best.pt")
            else:
                stale += 1

        with path.open("a", newline="") as file:
            fields = [
                "epoch", "loss", "entropy", "round_length", "decisions_per_second",
                "simulation_seconds", "training_seconds", "win_rate",
                "eval_round_length", "cards_per_loss", "points_per_round_conceded",
            ]
            writer = csv.DictWriter(file, fieldnames=fields)
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow({"epoch": epoch, **metrics})

        if stale >= config.checkpoint.patience:
            logger.info("Early stopping after %s missed improvements", stale)
            break

    best = checkpoint.load()
    model.cpu().eval()
    model.load_state_dict(best["model"])
    final_rounds = config.evaluation.final_rounds
    result = evaluate(model, final_rounds, opponent)
    logger.info(
        "Best epoch %s vs %s over %s rounds: %.2f%% wins",
        best["epoch"], opponent, final_rounds, result["win_rate"] * 100,
    )


if __name__ == "__main__":
    main()
