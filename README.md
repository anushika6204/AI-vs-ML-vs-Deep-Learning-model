# AI vs ML vs Deep Learning: Build and Compare

Classifying short support messages into `billing`, `bug` and `how-to`, using several approaches and one shared evaluation harness.

> **Status:** Rules, TF-IDF + SVM, the neural network and a rules + SVM router have been measured. The LLM agent is implemented but **has not been run**, so it has no results or real traces yet. The data is synthetic.

## Results

| Model | Test accuracy | Challenge accuracy (30 messages) |
|---|---|---|
| Rules | 93% | 37% |
| TF-IDF + SVM | 100% | 57% |
| Embedding network | 100% | 50% |
| Rules + SVM router | 100% | 60% |
| LLM agent | Not run | Not run |

The 100% scores mainly reflect template-generated data, where training and test messages look alike. The challenge set is hand-written with different phrasing. Latency and confusion matrices are in `Assessment_Report.pdf`.

## Setup

Requires Python 3.12.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python run_all.py      # train and evaluate
python test_agent.py   # offline agent control-flow tests (stub client)
python report.py       # rebuild the PDF (needs the earlier no-agent results)
python make_data.py    # regenerate the dataset
```

To include the LLM agent (PowerShell):

```powershell
$env:OPENAI_API_KEY="your-key"
python run_all.py
```

Never commit your API key.

## Project structure

| File | Purpose |
|---|---|
| `harness.py` | Seeded split and shared metrics |
| `m1_rules.py` | Regex rules |
| `m2_classic.py` | TF-IDF + linear SVM |
| `m3_deep.py` | Embedding network (TensorFlow) |
| `m4_agent.py` | LLM agent with `lookup_policy` tool |
| `router.py` | Hybrid router |
| `run_all.py` | Runs all evaluations |
| `messages.csv` | 600 synthetic messages |
| `data/challenge.csv` | 30 hand-written messages |
| `results.csv`, `results.json` | Measured results |

## Recommendation

Start with TF-IDF + SVM: it is fast, has no API cost and its feature weights can be inspected. It is not yet accurate enough for unattended routing, so real labelled messages are needed first.

## Reflection

**Approach.** Each classifier exposes the same predict function, so one harness scores them identically on a stratified 80/20 split with seed 42. This made accuracy, macro-F1, latency and cost directly comparable.

**Key finding.** A perfect score can be a warning. The SVM and network reached 100% on the test split but only 57% and 50% on newly phrased messages. The top SVM features included words such as "the" and "for", which suggests the model learned sentence templates as well as intent. A shared harness cannot fix unrepresentative data.

**Agent behaviour and tool use.** The agent may call `lookup_policy` to read a category definition before answering. It is limited to three model calls, and tools are disabled on the last one. Because the definitions are short and fixed, they could be placed directly in the prompt, so the tool may add cost without improving accuracy. This needs to be measured.

**Memory and robustness.** Memory is an exact-match cache, since each message is independent. Guardrails include an input length limit, an allow-list of labels, timeouts, retries and a fallback label. Stub tests cover a tool call, an invalid label, the step limit and a timeout. They check control flow only.

**Limitations and improvements.** The dataset is synthetic, the challenge set is small and only one seed was used. Next steps are to collect real messages, run the agent, and send uncertain or failed cases to a person instead of defaulting to `how-to`.
