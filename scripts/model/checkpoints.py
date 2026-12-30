from io import BytesIO
from pathlib import Path

import torch


class Checkpoint:
    def __init__(self, storage: str):
        self.path = Path("checkpoints/best.pt")
        self.bucket = None
        if storage == "supabase":
            from scripts.simulation.storage import supabase

            self.bucket = supabase.storage.from_("checkpoints")

    def load(self) -> dict | None:
        if self.bucket is None:
            if not self.path.exists():
                return None
            return torch.load(self.path, map_location="cpu", weights_only=True)

        if not self.bucket.exists(self.path.name):
            return None
        data = self.bucket.download(self.path.name)
        return torch.load(BytesIO(data), map_location="cpu", weights_only=True)

    def save(self, checkpoint: dict) -> None:
        if self.bucket is None:
            self.path.parent.mkdir(exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(self.path)
            return

        buffer = BytesIO()
        torch.save(checkpoint, buffer)
        self.bucket.upload(
            self.path.name,
            buffer.getvalue(),
            file_options={
                "content-type": "application/octet-stream",
                "upsert": "true",
                "cache-control": "0",
            },
        )
