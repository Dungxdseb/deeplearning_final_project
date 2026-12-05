# Nạp trọng số một lần, dùng lại để predict và xem attention.
import json
from pathlib import Path

import numpy as np

from data import END, SEQ_LEN, START
from model import ARTIFACTS, build_models


def decode_ids(ids, id_to_token):
    # Dãy số -> công thức: bỏ <start>, cắt tại <end> đầu tiên.
    ids = [int(i) for i in ids if i != START]
    if END in ids:
        ids = ids[:ids.index(END)]
    return " ".join(id_to_token[i] for i in ids)


class Predictor:
    def __init__(self, name, artifacts_dir=ARTIFACTS):
        artifacts_dir = Path(artifacts_dir)
        self.vocab = json.loads((artifacts_dir / "vocab.json").read_text(encoding="utf-8"))
        model, self.encoder, self.decoder = build_models(name, len(self.vocab))
        model.load_weights(str(artifacts_dir / f"{name}.weights.h5"))

    def greedy_steps(self, images, max_steps=SEQ_LEN - 1):
        """Sinh từng token cho một batch, kèm attention nếu có."""
        feats, *states = self.encoder.predict_on_batch(images)
        use_feats = len(self.decoder.inputs) == 2 + len(states)
        token = np.full((len(images), 1), START, dtype="int32")
        done = np.zeros(len(images), dtype=bool)
        for _ in range(max_steps):
            outputs = self.decoder.predict_on_batch([token] + ([feats] if use_feats else []) + states)
            logits = outputs[0]
            states = list(outputs[1:1 + len(states)])
            token = logits[:, -1].argmax(axis=-1).astype("int32")[:, None]
            scores = outputs[-1] if use_feats else None
            yield token[:, 0], scores
            done |= token[:, 0] == END
            if done.all():
                break

    def predict(self, images, beam_size=1, batch_size=None):
        """Ảnh xám uint8 (N, 64, 320, 1) -> danh sách công thức LaTeX."""
        if beam_size < 1:
            raise ValueError("beam_size phải >= 1")
        batch_size = batch_size or (256 if beam_size == 1 else 64)
        if beam_size > 1:
            return self._beam_search(images, beam_size, batch_size)
        results = []
        for start in range(0, len(images), batch_size):
            batch = images[start:start + batch_size]
            steps = [tokens for tokens, _ in self.greedy_steps(batch)]
            results.extend(decode_ids(row, self.vocab) for row in np.stack(steps, axis=1))
        return results

    def _beam_search(self, images, beam_size, batch_size):
        k = beam_size
        results = []
        for start in range(0, len(images), batch_size):
            feats, *states = self.encoder.predict_on_batch(images[start:start + batch_size])
            b = len(feats)
            use_feats = len(self.decoder.inputs) == 2 + len(states)
            feats = np.repeat(feats, k, axis=0)                       # mỗi ảnh k beam, nằm ở hàng i*k ... i*k+k-1
            states = [np.repeat(s, k, axis=0) for s in states]
            token = np.full((b * k, 1), START, dtype="int32")
            scores = np.tile([0.0] + [-np.inf] * (k - 1), b)          # lúc đầu chỉ 1 beam, tránh sinh k chuỗi trùng nhau
            finished = np.zeros(b * k, dtype=bool)
            lengths = np.zeros(b * k)
            history = np.zeros((b * k, 0), dtype="int32")
            for _ in range(SEQ_LEN - 1):
                outputs = self.decoder.predict_on_batch([token] + ([feats] if use_feats else []) + states)
                logits = outputs[0][:, -1].astype("float64")
                logits -= logits.max(axis=-1, keepdims=True)
                logp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))   # log-softmax
                logp[finished] = -np.inf                              # beam đã ra <end>: chỉ lặp lại <end>, điểm giữ nguyên
                logp[finished, END] = 0.0
                vocab = logp.shape[1]
                total = (scores[:, None] + logp).reshape(b, k * vocab)
                best = np.argsort(-total, axis=1)[:, :k]              # k ứng viên tốt nhất của mỗi ảnh
                parent = (best // vocab + np.arange(b)[:, None] * k).ravel()
                new_token = (best % vocab).ravel()
                scores = np.take_along_axis(total, best, axis=1).ravel()
                history = np.concatenate([history[parent], new_token[:, None]], axis=1)
                lengths = lengths[parent] + ~finished[parent]          # đếm token đến hết <end>
                finished = finished[parent] | (new_token == END)
                states = [s[parent] for s in outputs[1:1 + len(states)]]
                token = new_token[:, None].astype("int32")
                if finished.all():
                    break
            best_beam = (scores / lengths).reshape(b, k).argmax(axis=1) + np.arange(b) * k
            results += [decode_ids(history[i], self.vocab) for i in best_beam]
        return results
