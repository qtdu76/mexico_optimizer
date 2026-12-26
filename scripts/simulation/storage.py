import os
from dataclasses import asdict, replace

from supabase import create_client

from scripts.simulation.history import GameHistory


supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SECRET_KEY"],
)


def serialize_game(history: GameHistory) -> dict:
    data = asdict(replace(history, rounds=[]))

    for round_history in history.rounds:
        # Replay can reconstruct observations and possible actions.
        row = asdict(replace(round_history, decisions=[]))
        for decision in round_history.decisions:
            row["decisions"].append({
                "player_id": decision.player_id,
                "chosen_action": asdict(decision.chosen_action),
            })
        data["rounds"].append(row)

    return data


def save_game(history: GameHistory) -> str:
    data = serialize_game(history)
    result = supabase.table("games").insert(data).select("id").execute()
    return result.data[0]["id"]
