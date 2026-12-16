import re
RULES = [  # order matters: first match wins
 (re.compile(r"\b(how do i fix|crash\w*|error|broken|500|not working|stopped working|bug|blank screen|spins|vanish|logging me out|nothing happens|wrong totals)\b", re.I), "bug"),
 (re.compile(r"\b(how to|tutorial|steps to|docs|guidance|is it possible|any way|where can i|show me|where do i start|help me)\b", re.I), "how-to"),
 (re.compile(r"\b(refund|charged|billed|billing|payment|money|price|receipt|funds|discount|invoice for|my invoice)\b", re.I), "billing"),
]
def matches(text):
    return [lab for p, lab in RULES if p.search(text)]
def predict(text):
    m = matches(text)
    return m[0] if m else "how-to"
