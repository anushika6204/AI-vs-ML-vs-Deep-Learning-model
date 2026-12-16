"""Rules (exactly one category matched) -> SVM (confident) -> agent (rest; SVM if no API key)."""
import os, numpy as np, m1_rules, m2_classic, m4_agent
THRESHOLD = 0.3
route_log = []
def predict(text):
    m = set(m1_rules.matches(text))
    if len(m) == 1: route_log.append("rules"); return m.pop()
    s = np.sort(m2_classic.pipe.decision_function([text])[0])
    if s[-1]-s[-2] >= THRESHOLD: route_log.append("svm"); return m2_classic.predict(text)
    route_log.append("agent")
    return m4_agent.predict(text) if os.getenv("OPENAI_API_KEY") else m2_classic.predict(text)
