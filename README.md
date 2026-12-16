# Support message classifier: rules vs ML vs deep learning vs agent
Setup: `pip install -r requirements.txt` (Python 3.12)
- One command (local models): `python run_all.py`
- Data: `python make_data.py` | Agent tests: `python test_agent.py` | Report: `python report.py`
- Agent: set `OPENAI_API_KEY`, then `python run_all.py`
Files: m1_rules.py, m2_classic.py, m3_deep.py, m4_agent.py, router.py, harness.py.
Status: the LLM agent has NOT been run (no API key). Data is synthetic.

## Reflection
The most useful lesson is that a perfect score can be a warning. Templates gave the SVM and network 100% on the test split while the same models managed only about half to 57% on fresh phrasing. A shared, seeded harness made models comparable, but it could not make unrepresentative data representative.

Judgement about agents: this task is narrow and well defined, so a local model is the natural default. An agent earns its place when labels are scarce or wording varies widely. Its single tool returns static definitions that could simply sit in the prompt, so the tool loop adds calls without clear benefit here. Memory is only a cache, since each message is independent.

Robustness comes from the allow-list, the step limit, timeouts and fallbacks. One weakness remains: a fallback to how-to hides failures, so production code should route failures to a person and count them.
