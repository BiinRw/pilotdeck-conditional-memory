# ECSMem model configuration templates

The four `*.example.yaml` files are credential-free copies of this checkpoint's
experiment configurations. They preserve model settings but replace API keys
with environment references and omit local custom headers.

- Set `OPENAI_API_KEY` for the OpenAI-compatible configurations.
- Set `LOCAL_MODEL_API_KEY` for local Qwen services (use the key expected by
  your server, or a non-secret placeholder if that server does not require auth).
- Adjust provider URLs and available models for your deployment.
- Pass a template directly as a config path, or copy it to a local override.
  Existing scripts with fixed filenames may require local copies under those
  filenames; never commit populated credentials.

Example online demo, from `PilotDeck/ui` after setting the environment key:

```bash
ECSMEM_MODEL_CONFIG=../tests/benchmark/configs/openai_gpt41_mini_memory.example.yaml npm run ecsmem:demo
```

The existing tracked `openai_gpt5_mini_memory.yaml` has local changes excluded
from this checkpoint. Its working copy is intentionally left untouched.
Do not assume `.gitignore` protects files already tracked by Git.

The commit stores code and textual experiment records, not benchmark datasets,
run outputs, model weights, live SQLite databases or private credentials.
Built-in UI examples must be regenerated from the local qualitative archive
with `npm run ecsmem:prepare`; that archive is not bundled in this checkpoint.
