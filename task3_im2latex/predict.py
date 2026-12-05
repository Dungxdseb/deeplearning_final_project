import numpy as np
from data import SEQ_LEN, START, END


def decode_ids(ids, id_to_token):
    # dãy số -> công thức, dừng ở <end>
    tokens = []
    for i in ids:
        if i == END:
            break
        if i != START:
            tokens.append(id_to_token[i])
    return " ".join(tokens)


def greedy_decode(encoder, decoder_step, images, id_to_token, batch_size=256):
    # greedy: mỗi bước chọn token có xác suất cao nhất
    results = []
    for start in range(0, len(images), batch_size):
        feats, *states = encoder.predict_on_batch(images[start:start + batch_size])
        token = np.full((len(feats), 1), START, dtype="int32")
        done = np.zeros(len(feats), dtype=bool)
        steps = []
        for _ in range(SEQ_LEN - 1):
            outputs = decoder_step.predict_on_batch([token, feats] + states)
            states = outputs[1:1 + len(states)]
            next_token = outputs[0][:, 0].argmax(axis=1)
            steps.append(next_token)
            token = next_token.reshape(-1, 1).astype("int32")
            done |= next_token == END
            if done.all():
                break
        results += [decode_ids(row, id_to_token) for row in np.stack(steps, axis=1)]
    return results


def beam_search_decode(encoder, decoder_step, images, id_to_token, beam_size=5, batch_size=64):
    # Beam search: mỗi bước giữ k chuỗi có tổng log-xác suất cao nhất (greedy chỉ giữ 1).
    # Cuối cùng chọn chuỗi có log-xác suất trung bình mỗi token cao nhất, để không thiên vị chuỗi ngắn.
    # k chuỗi của ảnh thứ i nằm ở các hàng i*k ... i*k+k-1.
    k = beam_size
    results = []
    for start in range(0, len(images), batch_size):
        feats, *states = encoder.predict_on_batch(images[start:start + batch_size])
        b = len(feats)
        feats = np.repeat(feats, k, axis=0)
        states = [np.repeat(s, k, axis=0) for s in states]
        token = np.full((b * k, 1), START, dtype="int32")
        scores = np.tile([0.0] + [-np.inf] * (k - 1), b)     # bước đầu chỉ mở 1 chuỗi, tránh k chuỗi giống nhau
        finished = np.zeros(b * k, dtype=bool)
        lengths = np.zeros(b * k)
        history = np.zeros((b * k, 0), dtype="int32")
        for _ in range(SEQ_LEN - 1):
            outputs = decoder_step.predict_on_batch([token, feats] + states)
            logits = outputs[0][:, 0].astype("float64")
            logits -= logits.max(axis=1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))   # log-softmax
            # chuỗi đã ra <end> thì chỉ nối thêm <end>, điểm giữ nguyên
            logp[finished] = -np.inf
            logp[finished, END] = 0.0
            vocab = logp.shape[1]
            # điểm của mọi cách nối 1 token vào k chuỗi, rồi giữ k cách tốt nhất của mỗi ảnh
            total = (scores[:, None] + logp).reshape(b, k * vocab)
            best = np.argsort(-total, axis=1)[:, :k]
            parent = (best // vocab + np.arange(b)[:, None] * k).ravel()   # chuỗi cũ được nối tiếp
            new_token = (best % vocab).ravel()
            scores = np.take_along_axis(total, best, axis=1).ravel()
            history = np.concatenate([history[parent], new_token[:, None]], axis=1)
            lengths = lengths[parent] + ~finished[parent]                  # độ dài tính đến <end>
            finished = finished[parent] | (new_token == END)
            states = [s[parent] for s in outputs[1:1 + len(states)]]
            token = new_token[:, None].astype("int32")
            if finished.all():
                break
        best_beam = (scores / lengths).reshape(b, k).argmax(axis=1) + np.arange(b) * k
        results += [decode_ids(history[i], id_to_token) for i in best_beam]
    return results
