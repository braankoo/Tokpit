# Tokpit

A terminal cockpit for local LLMs. See which models fit your machine, run them
with Ollama or llama.cpp, compare their speed, chat, and let a coding agent work
on your files.

![A chat in Tokpit, with the speed of each reply and a graph of the context in use](docs/screenshots/chat.png)

*The screenshots come from the built-in demo: a made-up machine with made-up models.*

- [What it does](#what-it-does)
- [Install](#install)
- [First steps](#first-steps)
- [Commands and keys](#commands-and-keys)
- [How it works](#how-it-works)
- [Limits](#limits)
- [Development](#development)

## What it does

**Shows what fits.** For every model: whether it runs here now, only after
freeing memory, or not at all, and the largest context it can have. The figures
come from the model's own file, not from a table.
`✔` fits, `◐` fits once memory is freed, `✘` is too big.

![The catalog, with size, largest context and a verdict for each model](docs/screenshots/catalog.png)

**Runs models with the runner you choose.** Keep one model in Ollama and another
in llama.cpp at the same time. Both use the files Ollama downloaded, so nothing
is stored twice.

**Compares them.** The same question goes to every model and runner you pick, one
after the other, with writing speed, reading speed, loading time, memory and the
answers side by side. The results are remembered for your machine.

![Compare: one model in Ollama and in llama.cpp, with speeds and answers](docs/screenshots/compare.png)

**Shows what a chat costs.** Tokens read and written, tokens per second, and a
live graph of how full the context is.

**Codes with an agent.** [Pi](https://pi.dev) works in a folder you choose, using
your local model. It asks before it changes a file or runs a command.

![The agent has changed a file and asks before running the tests](docs/screenshots/agent.png)

**Remembers conversations.** Chats and agent work are saved by themselves. Search
them, continue where you stopped, or export them as Markdown.

![The list of saved conversations](docs/screenshots/history.png)

It also finds LM Studio, vLLM, MLX, KoboldCpp, Jan and other OpenAI-compatible
servers on your machine and shows their state. Chatting works through Ollama and
llama.cpp.

## Install

You need Linux or macOS, and:

- [Go](https://go.dev/dl/) 1.26 or newer, to build it
- [Ollama](https://ollama.com), to download models. Tokpit shows the install
  command if it is missing.
- Optional: llama.cpp, and [Pi](https://pi.dev) for the coding agent (Pi needs
  npm). Tokpit can install both.

```sh
go install github.com/braankoo/Tokpit/cmd/tokpit@latest
```

This puts `tokpit` into `~/go/bin`. If your shell cannot find it, add that folder
to your `PATH`:

```sh
export PATH="$PATH:$(go env GOPATH)/bin"
```

Or build it from a copy of the code:

```sh
git clone https://github.com/braankoo/Tokpit
cd Tokpit
go build -o tokpit ./cmd/tokpit
./tokpit
```

To look around without installing any models, run `tokpit --demo`. It changes
nothing on your machine.

## First steps

1. Run `tokpit`.
2. Press `4` for the Catalog and pick a model marked `✔`. `i` downloads it, after
   showing its size.
3. Press `3` for your models and `c` to chat.

`?` lists the keys for wherever you are.

![The main screen: machine, runtimes, models, catalog and tasks](docs/screenshots/overview.png)

## Commands and keys

| Command | |
|---|---|
| `tokpit` | start |
| `tokpit --demo` | start with a made-up machine; nothing real is read or changed |
| `tokpit --version` | print the version |
| `tokpit --help` | show the help |

### Everywhere

| Key | |
|---|---|
| `1` – `5` | go to a panel: Machine, Runtimes, Models, Catalog, Tasks |
| `tab`, `shift+tab` | next, previous panel |
| `↑` `↓` or `j` `k` | move in a list |
| `enter`, `esc` | into the main panel, and back |
| `[` `]` | previous, next tab |
| `H` | saved conversations |
| `+` `_` | make the panels larger or smaller |
| `R` | look for hardware and runtimes again |
| `?` | keys for this place |
| `q` | quit |

The mouse works too: click to focus, scroll with the wheel.

### 2 Runtimes

| Key | |
|---|---|
| `i` | install, after showing what it runs |
| `s` | start or stop |
| `o` | open llama.cpp's own chat page in the browser |

### 3 Models

| Key | |
|---|---|
| `c` | chat |
| `space` | load into memory, or unload |
| `r` | choose the runner: Ollama or llama.cpp |
| `m` | compare |
| `a` | coding agent, for models that can use tools |
| `t` | choose the context size, with the memory each needs |
| `d` | delete the model |
| `/` | filter |

### 4 Catalog

| Key | |
|---|---|
| `i` | install the model |
| `r` | look for new and popular models on ollama.com |
| `f` | show only what fits |
| `/` | filter; `enter` on a full name finds any model in Ollama's library |

### Chat and agent

| Key | |
|---|---|
| `enter` | send |
| `ctrl+j` | new line |
| `esc` | stop the reply or the agent; again to leave the input |
| `ctrl+r` | saved conversations |
| `pgup` `pgdn` | scroll |
| `/clear` | start a new chat; the old one stays saved |
| `ctrl+x` | close the agent |
| `y` `n` `a` | answer the agent: yes, no, always for this kind |

Before starting the agent: `f` chooses its folder, `i` installs Pi, and `o` opens
Pi's own interface in the whole window.

### Compare

| Key | |
|---|---|
| `space` | pick a model and runner |
| `p` | change the question |
| `l` | cut replies at 256 tokens, or let them finish |
| `enter` | run |
| `e` | change the choice afterwards |

### Saved conversations

Type to search. `enter` continues, `ctrl+e` exports, `ctrl+d` deletes.

## How it works

### Memory

```
available for models = available memory − reserve      reserve = max(2 GiB, 10% of RAM)
needed by a model    = weights + KV cache + overhead
KV cache             = context × Σ layers (KV heads × (key + value size)) × bytes per element
overhead             = 0.5 GiB + 5% of weights
```

Layer counts, KV heads and the trained context are read from each model's GGUF
file. For a model you have not downloaded, Tokpit reads only the first part of the
file from Ollama's registry.

- NVIDIA memory is added to the budget. On Apple Silicon the budget respects how
  much of the memory the GPU may use.
- Swap is never counted.
- The overhead is generous, so small models are overestimated. Models with a
  sliding window (Gemma 3, gpt-oss) are shown with an upper bound.
- `~` marks a figure that is estimated, not measured.

### Runners

Tokpit remembers the runner for each model. A model is only ever in one of them:
loading it in the other moves it. llama.cpp starts by itself when a model needs
it, on the first free port from 9931, and only programs on your machine can reach
it. It keeps running after you quit; `s` in Runtimes stops it.

### Compare

Each model is loaded with the same context, warmed up, asked and unloaded, so all
start equal. What was in memory before is loaded again at the end. One run is
noisy, so a difference under 10% is called a tie.

### Coding agent

Pi gets your model for that session only; its own settings stay as they are. With
Ollama, Tokpit creates a temporary model named `tokpit-agent`, because Ollama
gives other programs only its small default context. It is removed when the agent
closes. While the agent is open, its model cannot be unloaded, moved or deleted.

### Your data

| What | Linux | macOS |
|---|---|---|
| Settings | `~/.config/tokpit` | `~/Library/Application Support/tokpit` |
| Conversations, speeds, llama.cpp | `~/.local/share/tokpit` | `~/Library/Application Support/tokpit` |
| Model information | `~/.cache/tokpit` | `~/Library/Caches/tokpit` |

Conversations are plain files that only your user can read. Agent sessions are
also kept by Pi; deleting one in Tokpit deletes both.

There is no telemetry, and your chats stay on your machine. Tokpit goes online for
model information from Ollama's registry when it starts, for the model list when
you refresh the catalog, and for what you install. The agent can run commands you
allow, and those can use the network.

## Limits

- **The agent's question is not a sandbox.** A command you allow can do anything
  you can. Use a folder that is in git or that you can lose.
- Small models make mistakes and can be slow as agents, above all without a
  dedicated GPU.
- Ollama offers no API for its model list, so refreshing the catalog reads its web
  page. If that page changes, refreshing stops working and the list you have stays.
- macOS is supported in the code but has not been tried on a real Mac yet.
  Windows is not supported.

## Development

```sh
go test ./...                    # all tests
TOKPIT_LIVE=1 go test ./...      # also against ollama.com and an installed Pi
go test ./internal/ui -run Snapshot -update   # after changing a screen
docs/screenshots/make.sh         # new screenshots, from the demo
```

## License

[MIT](LICENSE)
