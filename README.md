# QueryKestrel

QueryKestrel answers research questions from public sources and an optional local file. It can look up a historical Wikipedia revision, compare papers or software releases, inspect a workbook, and calculate a result from the evidence it finds.

The agent uses a LangGraph workflow and an OpenAI-compatible chat model with tool calling. It plans complex questions, collects evidence, and checks a proposed answer against that evidence and the requested format. Simple arithmetic takes a shorter path. When evidence is missing or contradictory, the agent can try once more with a fresh context and compare the two answers. It can still return an unverified answer. Use `--json` to inspect the verdict, tool calls, sources and token usage.

## GAIA validation results

These are recorded results for the underlying **2.6.1 agent** before standalone packaging. The official GAIA scorer evaluated one run per configuration. Accuracy counts unanswered questions as incorrect.

| GAIA validation set | Strategy | Correct | Accuracy | Answered |
| --- | --- | ---: | ---: | ---: |
| Level 1 | Single pass | 39/53 | 73.6% | 49/53 |
| Level 1 | Selective second pass | 40/53 | **75.5%** | 53/53 |
| Level 2 | Selective second pass | 53/86 | **61.6%** | 77/86 |

The validation questions had already been used during development. These results cover Levels 1 and 2 only. They do not establish held-out performance or a full GAIA score. On Level 1, five answers improved and four regressed between runs.

The runs used DeepSeek Flash, Brave Search and Wikipedia, with browser access, vision, audio transcription and Docker computation enabled. The initial budget was 180 seconds, 10 steps and 12 tool calls. The optional second pass allowed another 120 seconds, 6 steps and 8 tool calls, followed by up to 20 seconds for comparing answers. The default installation leaves several of those tools off. Model behavior, search results and available tools can all change the outcome.

## Quick start

Use Python 3.11 or newer. Python 3.12 is recommended if you plan to install the optional CPU detectors. From the repository root in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
Copy-Item .env.example .env
```

On Linux or macOS, activate with `source .venv/bin/activate` and copy the settings with `cp .env.example .env`. For development, use `python -m pip install -e .`.

Set `LLM_API_KEY` in `.env` or the process environment. The default model is `deepseek-flash` at `https://api.deepseek.com`, where `DEEPSEEK_API_KEY` also works. For another provider, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` together. QueryKestrel reads `.env` from the current directory. Existing environment variables take precedence.

```powershell
querykestrel --question "What is 17 * 23?"
querykestrel --question "Which region has the largest total revenue?" --file sales.xlsx --json
```

Use your own workbook for the second example. You can also run `python -m querykestrel` with the same arguments. The CLI prints the answer by default and exits with a nonzero status if it cannot produce one.

### Python

```python
from querykestrel import QueryKestrel

agent = QueryKestrel()
result = agent.ask("What is 17 * 23?")
print(result["final_answer"])
print(result["verification_diagnostics"]["category"])
```

Pass `attachment="sales.xlsx"` to `ask` to include a file. The agent accepts one local file up to 10 MiB. Supported inputs include UTF-8 text, CSV, JSON, Python source, PDF, XLSX/XLSM, DOCX, PPTX, ZIP, text PDB, images and audio. Both passes use the same validated snapshot. Media tools need additional configuration.

**Data and cost.** Questions, search terms and relevant file content can reach external providers. Use files you have permission to share. Model and search calls can incur charges. Set `SECOND_PASS_ENABLED=false` to limit execution to one pass. Keep `.env`, traces and diagnostic output private. No dataset login, scoring service or submission workflow is required.

## Optional tools

See [the settings template](.env.example) for limits, provider settings, cost estimates and tracing controls.

| Capability | Setup |
| --- | --- |
| Web research | The default search uses DDGS and Wikipedia without additional credentials. Set `BRAVE_API_KEY` to prefer Brave with the example settings. For the benchmark provider order, use `RESEARCH_SEARCH_PROVIDERS=brave,wikipedia` and `GENERAL_SEARCH_PROVIDERS=brave`. |
| Browser fallback | Run `python -m pip install ".[browser]"` and `python -m playwright install chromium`, then set `RESEARCH_BROWSER_ENABLED=true`. |
| Images, scanned PDFs and video frames | Set `VISION_MODEL` to a vision-capable model. A separate endpoint needs both `VISION_BASE_URL` and `VISION_API_KEY`. Video tools sample directly accessible public video URLs. |
| Audio | Use `TRANSCRIPTION_PROVIDER=deepseek` for DeepSeek or configure an OpenAI-compatible transcription model and endpoint. A separate provider needs its own key. FFmpeg is discovered on PATH or through `imageio-ffmpeg`. |
| Chess and bird detection | On Python 3.12, run `python -m pip install -r requirements-detectors.txt`. Enable `CHESS_RECOGNITION_ENABLED` or `BIRD_DETECTION_ENABLED` as needed. First use downloads and verifies model weights. For chess move analysis, install Stockfish and set `STOCKFISH_PATH` if it is outside PATH. |
| Tracing | Set `OBSERVABILITY_ENABLED=true` for local events. For Langfuse, install `python -m pip install ".[tracing]"`, select `OBSERVABILITY_BACKEND=langfuse` and supply the Langfuse settings. Content export is off by default. |

### Sandboxed Python

Arithmetic and spreadsheet tools work without Docker. To let the model run Python, use a Docker daemon configured for Linux containers. From this checkout in PowerShell, run

```powershell
docker build -t querykestrel-sandbox:local sandbox
$env:COMPUTATION_IMAGE = docker image inspect querykestrel-sandbox:local --format '{{.Id}}'
python -m querykestrel.preflight --image $env:COMPUTATION_IMAGE
if ($LASTEXITCODE -eq 0) { $env:COMPUTATION_ENABLED = 'true' }
```

The preflight checks isolation and resource limits. Its record under `runs/querykestrel/` expires after 24 hours and must match the image ID and limits. Run from the same directory. Generated code runs in a network-disabled container with explicitly staged inputs. There is no host Python fallback.

## Tests and license

Run `python -m unittest discover -s tests` from the checkout. The tests use synthetic data and a local model endpoint and require no paid credentials.

QueryKestrel is distributed under the [MIT License](LICENSE). The bundled [chess diagram recognizer](querykestrel/vendor/chess_diagram_to_fen/UPSTREAM.md) retains its [upstream MIT license](querykestrel/vendor/chess_diagram_to_fen/LICENSE). External dependencies and model weights have their own terms.
