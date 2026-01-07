# RAG Chatbot

## Getting Started

### 1. Clone the Repository


First, clone this repository to your local machine:

```bash
git clone https://github.com/pthoa13/rag-bot.git
cd rag-bot
```

```bash
EXPORT PYTHONPATH = .
```

### 2. Environment Setup

This project uses `uv` for virtual environment and dependency management.

**a. Install `uv`**

If you don't already have `uv` installed, run the following command (or see the [official installation guide](https://docs.astral.sh/uv/install/)):

* On macOS and Linux:
    ```bash
    curl -LsSf [https://astral.sh/uv/install.sh](https://astral.sh/uv/install.sh) | sh
    ```
* On Windows (PowerShell):
    ```bash
    powershell -c "irm [https://astral.sh/uv/install-powershell.ps1](https://astral.sh/uv/install-powershell.ps1) | iex"
    ```

**b. Create and Activate the Virtual Environment**

1.  Create the virtual environment (commonly named `.venv`):
    ```bash
    uv venv
    ```

2.  Activate the environment:
    * On macOS and Linux:
        ```bash
        source .venv/bin/activate
        ```
    * On Windows (CMD):
        ```bash
        .venv\Scripts\activate
        ```

---

### 3. Install Dependencies

Once the virtual environment is activated, install all required packages using the `make` command:

```bash
make sync
```

### 4. Run Aplication

Download indexes of chroma and .db from [source](https://drive.google.com/drive/folders/1fzh_IiJwiv_OYv6KEvAgBYPabg6BevkD?usp=sharing) and put it into root of this project.
```bash
python -m frontend.fastapi_app
```