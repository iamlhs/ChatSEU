# ChatSEU-Align

ChatSEU-Align is a Python 3.10 project for alignment experiments using
`Qwen/Qwen3-4B-Instruct-2507`.

## Configuration

The default configuration is in `configs/base.yaml`. Load it from Python with
`chatseu.load_config`. All paths declared in the configuration are relative to
the project root so runs stay portable across machines.

## Development

Install the development dependencies and run the focused configuration test:

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/test_config.py -v
```

Optional dependency groups are separated by purpose:

- `dev` contains test and lint tooling.
- `train` contains the training stack.
- `app` contains the interactive application dependency.
