from __future__ import annotations

from hashlib import sha256

import cv2
import torch

from . import model as _model
from . import reference_prompt as _reference_prompt
from . import tokens as _tokens


def preprocess(q, indices, root, processor):
    path = root / q["media"]
    if (
        not path.resolve().is_relative_to(root.resolve())
        or _tokens.digest(path) != q["sha256"]
    ):
        raise ValueError(f"Media mismatch for clip {q['clip']}")
    if len(indices) < 8 or indices[-1] <= indices[0]:
        raise ValueError("Video questions require at least eight sampled frames")
    frames = _model.read_frames(path, indices, 32)
    cap = cv2.VideoCapture(str(path))
    try:
        fps = (len(frames) - 1) * cap.get(cv2.CAP_PROP_FPS) / (indices[-1] - indices[0])
    finally:
        cap.release()
    if len(frames) != min(32, len(indices)) or fps <= 0:
        raise ValueError("Invalid frame selection")
    inp = processor(
        text=["<|video_pad|>"],
        videos=[frames],
        return_tensors="pt",
        videos_kwargs={
            "fps": [fps],
            "size": {"shortest_edge": 4 * 28 * 28, "longest_edge": 256 * 28 * 28},
        },
    )
    return (inp, len(frames), fps)


class Reader:
    """Only immutable video states are shared. Every suffix is independent."""

    def __init__(self, m, p, packet, indices):
        self.m, self.p, self.indices = (m, p, indices)
        inp, self.n, self.fps = packet
        grid = inp.video_grid_thw
        self.seconds = float(inp.second_per_grid_ts[0])
        (block,) = m.model.get_video_features(
            inp.pixel_values_videos.to(m.device), grid.to(m.device)
        )
        self.video = (block, grid[0].tolist())
        chat = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "video", "video": None}]},
        ]
        args, _ = _tokens.assemble(m, p, chat, [], self.video, seconds=self.seconds)
        slot = m.config.video_token_id
        ids = args["input_ids"]
        cut = int((ids[0] == slot).nonzero()[-1].item()) + 2
        ids = ids[:, :cut].to(m.device)
        if ids[0, -1].item() != p.tokenizer.convert_tokens_to_ids("<|vision_end|>") or (
            ids == slot
        ).sum().item() != len(block):
            raise ValueError("Incomplete scene")
        self.emb = m.get_input_embeddings()(ids)
        self.emb[ids == slot] = block
        self.pos = args["position_ids"][:, :, :cut].to(m.device)
        self.start = int(self.pos[1:].max().item()) + 1
        self.cut = cut
        self._cache = None
        self.memo = {}
        self.calls = 0

    @property
    def cache(self):
        if self._cache is None:
            self._cache = self.m(
                inputs_embeds=self.emb,
                position_ids=self.pos,
                use_cache=True,
                logits_to_keep=1,
            ).past_key_values
        return self._cache

    def forward(self, ids, offset):
        m = self.m
        ids = torch.as_tensor([ids], device=m.device)
        h = m.get_input_embeddings()(ids)
        steps = torch.arange(offset, offset + ids.shape[1], device=m.device)
        pos = steps.view(1, 1, -1) + torch.tensor(
            [self.cut] + [self.start] * 3, device=m.device
        ).view(4, 1, 1)
        if self.cache.get_seq_length() != self.cut + offset:
            raise RuntimeError("Suffixes leaked into one another")
        self.calls += 1
        return (
            m(
                inputs_embeds=h,
                position_ids=pos,
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=1,
            )
            .logits[0, -1]
            .float()
        )

    def ask(self, text, vocabulary):
        key = (text, vocabulary)
        if key in self.memo:
            return self.memo[key]
        tok = self.p.tokenizer
        ids = tok.encode(text, add_special_tokens=False)
        vocab = [tok.encode(k, add_special_tokens=False) for k in vocabulary]
        if any(len(v) != 1 for v in vocab):
            raise ValueError(f"Not a token grammar {vocabulary} {vocab}")
        logits = self.forward(ids, 0)
        self.cache.crop(self.cut)
        scores = logits[[v[0] for v in vocab]]
        raw = int(logits.argmax())
        token = vocabulary[int(scores.argmax())]
        item = {
            "token": token,
            "raw": tok.decode([raw]),
            "confidence": float(scores.softmax(-1).max()),
            "length": len(ids) + self.cut,
        }
        self.memo[key] = item
        return item

    def generate(self, text, budget):
        """Greedily decode a short motion label, then restore the video prefix."""
        if budget < 1:
            raise ValueError("Expected a positive token budget")
        tok = self.p.tokenizer
        ids = tok.encode(text, add_special_tokens=False)
        stop_ids = (
            tok.convert_tokens_to_ids("<|im_end|>"),
            tok.convert_tokens_to_ids("<|endoftext|>"),
        )
        output = []
        offset = 0
        cache = self.cache
        try:
            for _ in range(budget):
                token = int(self.forward(ids, offset).argmax())
                offset += len(ids)
                if token in stop_ids:
                    break
                output.append(token)
                ids = [token]
        finally:
            cache.crop(self.cut)

        raw = tok.decode(output)
        label = raw.partition(".")[0].strip()
        if not label or "<|" in raw:
            raise ValueError("Unexpected translation")
        return {
            "token": label,
            "raw": raw,
            "ids": output,
            "length": self.cut + offset,
        }

    def original(self, q):
        chat = _reference_prompt.reference_messages(
            [None] * self.n,
            self.fps,
            self.indices,
            q["question"],
            q["choices"],
            chapters=False,
        )
        raw, prob, n = _tokens.predict(
            self.m, self.p, chat, [], self.video, seconds=self.seconds
        )
        return {"token": raw.strip(), "raw": raw, "confidence": prob, "length": n}


def order(item):
    clip, _qs = item
    return sha256(str(clip).encode()).digest()
