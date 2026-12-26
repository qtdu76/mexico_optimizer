from argparse import ArgumentParser

from scripts.model.models import RandomModel
from scripts.simulation import initialize_game, simulate_game


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument(
        "--record", action="store_true", help="Record each game in memory"
    )
    parser.add_argument(
        "--save", action="store_true", help="Save games to Supabase"
    )
    args = parser.parse_args()

    if args.save:
        from scripts.storage import save_game

    model_1 = RandomModel()
    model_2 = RandomModel()

    for _ in range(args.games):
        state = initialize_game(model_1, model_2)
        history = simulate_game(state, record_history=args.record or args.save)

        print(f"Player {history.winner + 1} wins")
        print(f"Scores: {history.scores[0]} - {history.scores[1]}")

        if args.record:
            decisions = sum(len(r.decisions) for r in history.rounds)
            print(f"Recorded {len(history.rounds)} rounds, {decisions} decisions")

        if args.save:
            game_id = save_game(history)
            print(f"Saved game {game_id}")
