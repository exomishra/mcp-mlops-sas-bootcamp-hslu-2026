# Background Setup

If you're unfamiliar with any of the tools assumed in [setup_instructions.md](./setup_instructions.md), this guide covers the basics for macOS, Linux, and Windows.

---

## Terminal

You'll run all setup commands and many exercises from the terminal (also called command line or shell).

**macOS:**
- Open **Terminal** (search in Spotlight) or install [iTerm2](https://iterm2.com/)
- Default shell is `zsh`

**Linux:**
- Open your distribution's terminal emulator (Ctrl+Alt+T on Ubuntu/Debian)
- Default shell is usually `bash`

**Windows:**
- Install [Windows Terminal](https://apps.microsoft.com/detail/9n0dx20hk701) from the Microsoft Store
- We recommend using **PowerShell** or **WSL** (Windows Subsystem for Linux)
- For WSL: run `wsl --install` in PowerShell as Administrator, then follow the Linux instructions inside WSL

**Key commands to know:**
```bash
cd folder_name      # change directory
ls                  # list files (dir on Windows PowerShell)
pwd                 # print current directory
```

---

## IDE (VS Code) {#ide}

We strongly recommend [Visual Studio Code](https://code.visualstudio.com/).

**Install:**
1. Download from [code.visualstudio.com](https://code.visualstudio.com/) (all platforms)
2. Install these extensions (Ctrl+Shift+X → search):
   - **Python** (Microsoft)
   - **Jupyter** (Microsoft)
   - **Pylance** (Microsoft)

**Useful shortcuts:**
- `` Ctrl+` `` — open integrated terminal
- `Ctrl+Shift+P` — command palette
- `Ctrl+P` — quick file open

---

## Python {#python}

You need Python 3.10 or higher. Check your version:

```bash
python --version
# or
python3 --version
```

### Installing and managing Python versions with pyenv

We recommend [pyenv](https://github.com/pyenv/pyenv) to install and switch between Python versions. It keeps your system Python untouched.

**macOS/Linux:**
```bash
# Install pyenv
curl https://pyenv.run | bash

# Add to your shell (restart terminal after)
echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.zshrc
echo 'export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.zshrc
echo 'eval "$(pyenv init -)"' >> ~/.zshrc

# Install Python 3.12
pyenv install 3.12
pyenv global 3.12        # set as default
python --version          # should show 3.12.x
```

**Windows:**
- Use [pyenv-win](https://github.com/pyenv-win/pyenv-win):
```powershell
# Install via PowerShell
Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/pyenv-win/pyenv-win/master/pyenv-win/install-pyenv-win.ps1" -OutFile "./install-pyenv-win.ps1"; &"./install-pyenv-win.ps1"

# Install Python
pyenv install 3.12.0
pyenv global 3.12.0
```

### Switching Python versions

```bash
pyenv versions            # list installed versions
pyenv global 3.12         # set default globally
pyenv local 3.12          # set for current directory only
```

You can also use `uv` (see [below](#uv)) to specify the Python version per project:
```bash
uv venv --python 3.12    # creates a venv with Python 3.12
```

---

## Git {#git}

Check if Git is installed:

```bash
git --version
```

### Installing Git

**macOS:**
```bash
# Git comes with Xcode Command Line Tools
xcode-select --install

# Or via Homebrew
brew install git
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install git
```

**Windows:**
```powershell
# Download from https://git-scm.com/download/win
# Or via winget:
winget install Git.Git
```

### Basic Git configuration

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

---

## uv (Python package manager) {#uv}

[uv](https://docs.astral.sh/uv/) is a fast Python package manager that replaces pip, virtualenv, and pip-tools.

### Installing uv

**macOS/Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or via Homebrew (macOS)
brew install uv
```

**Windows:**
```powershell
pip install uv

# Or via winget
winget install astral-sh.uv
```

### Key uv commands

```bash
uv venv              # create a virtual environment (.venv/)
uv sync              # install all dependencies from pyproject.toml
uv pip install X     # install a specific package
uv run python ...    # run a command inside the venv
```

### Why uv?

- 10-100x faster than pip
- Handles virtual environments automatically
- Reproducible installs via lock files
- Used throughout this bootcamp

---

## Virtual environments

A virtual environment isolates your project's Python packages from the system Python.

```bash
# Create (done once)
uv venv

# Activate
source .venv/bin/activate      # macOS/Linux
.venv\Scripts\activate         # Windows

# Your prompt should now show (.venv)
# All pip/uv installs go into this environment

# Deactivate when done
deactivate
```

---

## Troubleshooting

**"python: command not found"**
- Try `python3` instead of `python`
- On Windows, make sure Python is in your PATH

**"uv: command not found"**
- Close and reopen your terminal after installing uv
- Or add `~/.cargo/bin` to your PATH (macOS/Linux)

**"Permission denied" errors**
- On macOS/Linux, don't use `sudo` with uv or pip
- On Windows, run your terminal as Administrator if needed

**"Port already in use" errors**
- Another process is using the port. Find and kill it:
  ```bash
  lsof -i :8000    # macOS/Linux — find the process
  kill -9 <PID>    # kill it
  ```

---

Back to [Setup Instructions](./setup_instructions.md)
