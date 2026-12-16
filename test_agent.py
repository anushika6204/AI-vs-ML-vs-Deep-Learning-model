"""Offline tests of the agent's control flow with a STUB client. Not LLM results."""
import json, types, m4_agent as A
class Msg:
    def __init__(s, content=None, calls=None): s.content, s.tool_calls = content, calls
    def model_dump(s, **k): return {"role": "assistant", "content": s.content}
call = types.SimpleNamespace(id="c1", function=types.SimpleNamespace(name="lookup_policy", arguments='{"category":"bug"}'))
def stub(script):
    it = iter(script)
    def create(**k):
        x = next(it)
        if isinstance(x, Exception): raise x
        return types.SimpleNamespace(usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=10), choices=[types.SimpleNamespace(message=x)])
    A._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
class APITimeoutError(Exception): pass
cases = [("tool_then_answer", [Msg(calls=[call]), Msg('{"label":"bug"}')], "bug"),
         ("invalid_label_fallback", [Msg('{"label":"sales"}')], "how-to"),
         ("step_limit", [Msg(calls=[call])]*3, "how-to"),
         ("timeout_fallback", [APITimeoutError()], "how-to")]
for name, script, want in cases:
    stub(script); A.memory.clear()
    got = A.predict(f"test message {name}")
    print(name, "PASS" if got == want else "FAIL", got)
