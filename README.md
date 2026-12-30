# Post Generation Assistant

An assistant for generating LinkedIn posts, built with LangGraph and LangChain, with a self-correction mechanism. You provide a topic, and the system writes a post itself, evaluates it, and improves it if needed before showing the result.

## What the project is for

The project shows how to build a simple, multi-step workflow with a large language model (LLM):

- **Writer** creates a short, engaging LinkedIn post based on the given topic. In subsequent attempts it takes the feedback from the previous version into account.
- **Critic** evaluates the generated text. The post is accepted if it has fewer than 300 characters and contains emojis. The critic's response must start with the word `YES` or `NO`, followed by a justification.
- **Self-correction loop** – if the critic rejects the post, the system goes back to the writing step. At most 3 attempts are made to avoid an infinite loop.

The workflow is built in LangGraph as a state graph (`GraphState`) with the `writer` and `critic` nodes and a conditional edge (`should_continue`). Models are called through OpenRouter, so you can use many LLM providers with a single API key.

### Project structure

- `main.py` – state definition, nodes, conditional logic, and graph construction and execution.
- `test_main.py` – pytest tests for the routing logic and the `writer_node` and `critic_node` nodes (without real API calls).
- `conftest.py` – sets a test `OPENROUTER_API_KEY` so that the `main` module can be imported in tests.
- `requirements.txt` – list of project dependencies.

## Requirements

- Python 3.10 or newer
- An account on [OpenRouter](https://openrouter.ai/) and an API key

## Installation

1. Clone the repository and go to the project directory:

   ```bash
   git clone <repository-url>
   cd post_generation_assistant
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, activation looks like this: `.venv\Scripts\activate`.

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Configuration

The project requires the `OPENROUTER_API_KEY` environment variable containing your OpenRouter API key. Do not put the key directly in the code.

Linux / macOS:

```bash
export OPENROUTER_API_KEY="your-api-key"
```

Windows (PowerShell):

```powershell
$env:OPENROUTER_API_KEY = "your-api-key"
```

You can change the model in `main.py`, in the `model` parameter of the `ChatOpenAI` object (default: `openai/gpt-4o-mini`). Model names must be given in the `provider/model` format used by OpenRouter.

## Running

After setting the key, run the script:

```bash
python main.py
```

The program asks for a post topic. When the loop finishes, it prints the work stages (writing attempts and evaluation results) and the final version of the post in the `=== FINAL POST ===` section. An empty topic is rejected.

## Tests

The tests work without a connection to the API – the model is replaced with a fake implementation. Run them with:

```bash
pytest test_main.py -v
```

The tests check, among other things, the loop termination conditions, the counting of attempts, and the parsing of the critic's response (`YES` / `NO`).

## Notes

- The tests do not check real model responses or the end-to-end operation of the graph.
- The attempt limit is 3 – changing it requires editing the condition in the `should_continue` function.
