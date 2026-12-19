# Qwen Harness

A dual-model local and mobile AI agent workbench for **Qwen4-35B-A3B** (LLM) and **Qwen-Image-2.1** (image generation & editing), powered by Google Colab GPUs.

## Features
- **One-Tap `Simple` / `Full` Modes**: Switch instantly between a clean phone-friendly chat/image interface (`Simple`) and the complete developer workbench (`Full`).
- **GitHub Pages + Full Colab Harness (Option B)**: Open one permanent URL on your phone (installable as a Home Screen PWA), connect to Colab **Cell 6** via a 1-tap `#backend=...&token=...` Magic Link, and use chat, images, memory, files, terminal, git diffs, checkpoints, skills, workflows, hooks, and automations even when your PC is off.
- **Security**: Bearer token auth (`QWEN_HARNESS_ACCESS_TOKEN`) protects `/api/*` and `/preview/*` on remote Colab tunnels; Magic Link tokens live only in the URL fragment (`#...`), never sent to GitHub's servers, and are immediately stripped from the address bar on load.

## Phone Setup (GitHub Pages + Google Colab)
1. Enable **GitHub Pages** in your repo: **Settings → Pages → Source: GitHub Actions**.
2. Push to `main` to deploy the UI to `https://<your-username>.github.io/<repo-name>/`.
3. Open [`colab/Qwen_Harness_Colab_GPU.ipynb`](colab/Qwen_Harness_Colab_GPU.ipynb) in Google Colab (L4 GPU) and run **Cells 1 → 6**.
4. In **Cell 6**, enter your `GITHUB_REPO_URL` and `GITHUB_PAGES_URL` to print your **1-Tap Phone Magic Link** (both Simple and Full modes) and scan or tap it on your phone.

## Local PC Setup
```bash
uv run uvicorn backend.server:app --host 127.0.0.1 --port 4173
```
Then open `http://127.0.0.1:4173`.
