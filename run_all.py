import json, os, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from harness import *
import m1_rules, m2_classic, m3_deep, m4_agent, router

res = [evaluate("Rules", m1_rules.predict), evaluate("TF-IDF + SVM", m2_classic.predict)]
dl, secs, hist = m3_deep.fit(train)
res.append(evaluate("Embedding net", dl))
if os.getenv("OPENAI_API_KEY"):
    res.append(evaluate("LLM agent", m4_agent.predict, cost_fn=lambda: m4_agent.spend, reset=m4_agent.memory.clear))
    for t in test.text[:3]:
        m4_agent.memory.pop(t, None); m4_agent.predict(t, save_trace=True)
else:
    print("OPENAI_API_KEY not set: agent NOT evaluated")
res.append(evaluate("Hybrid" + ("" if os.getenv("OPENAI_API_KEY") else " (no agent)"), router.predict,
                    cost_fn=lambda: m4_agent.spend, reset=m4_agent.memory.clear))
routes = router.route_log[1:1+len(test)]
curve = []
for n in [100, 200, 400]:
    sub = train_test_split(train, train_size=n, stratify=train.label, random_state=SEED)[0]
    svm = m2_classic.build(sub); net, s, _ = m3_deep.fit(sub)
    row = {"n": n, "net_secs": round(s, 2)}
    for k, f in [("svm", lambda t: svm.predict([t])[0]), ("net", net)]:
        for d, data in [("test", test), ("ch", challenge)]:
            row[f"{k}_{d}"] = round(accuracy_score(data.label, [f(t) for t in data.text]), 4)
    curve.append(row)
out = {"results": res, "curve": curve, "train_secs": round(secs, 2),
       "loss": [round(x, 4) for x in hist["loss"]], "acc": [round(x, 4) for x in hist["accuracy"]],
       "top": m2_classic.top_features(), "routes": {k: routes.count(k) for k in ["rules", "svm", "agent"]},
       "dist": {"train": train.label.value_counts().to_dict(), "test": test.label.value_counts().to_dict()}}
json.dump(out, open("results.json", "w"), indent=1)
pd.DataFrame(res).drop(columns=["cm", "challenge_cm", "errors"]).to_csv("results.csv", index=False)
open("training_log.txt", "w").write("".join(f"epoch {i+1} loss {l:.4f} acc {a:.4f}\n" for i, (l, a) in enumerate(zip(out["loss"], out["acc"]))))
