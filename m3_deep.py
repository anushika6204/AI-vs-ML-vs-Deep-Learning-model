"""Embedding-average network (TensorFlow/Keras)."""
import re, time, numpy as np, tensorflow as tf
from harness import train, LABELS, SEED
tf.keras.utils.set_random_seed(SEED); tf.config.experimental.enable_op_determinism()
MAXLEN = 40
tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())

def fit(df, epochs=40, lr=1e-2):
    tf.keras.utils.set_random_seed(SEED)
    vocab = {w: i+2 for i, w in enumerate(sorted({w for t in df.text for w in tok(t)}))}
    def enc(t):
        ids = [vocab.get(w, 1) for w in tok(t)][:MAXLEN]      # 1 = unknown, 0 = padding
        return ids + [0]*(MAXLEN-len(ids))
    model = tf.keras.Sequential([tf.keras.layers.Input((MAXLEN,), dtype="int32"),
        tf.keras.layers.Embedding(len(vocab)+2, 64, mask_zero=True),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(len(LABELS))])
    model.compile(tf.keras.optimizers.Adam(lr), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])
    t = time.perf_counter()
    h = model.fit(np.array([enc(x) for x in df.text]), np.array([LABELS.index(y) for y in df.label]), batch_size=32, epochs=epochs, verbose=0)
    secs = time.perf_counter()-t
    infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    predict = lambda s: LABELS[int(np.argmax(infer(tf.constant([enc(s)])).numpy()))]
    return predict, secs, h.history
