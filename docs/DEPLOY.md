# Deploy to Hugging Face Spaces (manual, one time)

The `Dockerfile` is set up for a free Docker Space: it runs as user 1000, serves on port 7860,
and bakes both models and a demo index (built from `eval/corpus.jsonl`) into the image.
The hosted demo therefore answers over a **frozen snapshot of news**, not live feeds.

Status: this has not been built or deployed yet. The first Space build is the first real test of the Dockerfile.

## Steps

1. On huggingface.co, create a token with **write** access (Settings, Access Tokens).
2. Create a new Space: SDK **Docker**, hardware **CPU basic (free)**, any name, public or private.
3. From this repo, add the Space as a git remote and push `main` to it:

   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push --force space main
   ```

   When git asks for a password, paste the token. `--force` is needed once because a new Space starts with its own README commit.
4. Open the Space page and watch the build log. The first build takes several minutes (torch, two models, indexing 846 articles).
5. Optional: in the Space's Settings, add a secret named `LLM_API_KEY` (and `LLM_MODEL` if you want another model). Without it the app answers in extractive mode.

## Notes
- The free CPU tier sleeps after a period of inactivity and wakes on the next visit.
- The Space reads the `title`, `sdk`, and `app_port` fields at the top of `README.md`.
- To update the Space later, push `main` to the `space` remote again.
