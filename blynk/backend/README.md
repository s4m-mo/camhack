## Run

Serve the API **and** the static client over HTTPS using the self-signed
certificate in `blynk/server.crt` / `blynk/server.key`:

```
uv run python main.py
```

Then open https://localhost:8000 (accept the self-signed cert warning).

Equivalent CLI form (no `__main__` block needed):

```
uv run uvicorn main:app --host 0.0.0.0 --port 8000 \
    --ssl-certfile ../server.crt --ssl-keyfile ../server.key
```

### Plain HTTP (no SSL)

```
uv run fastapi dev main.py --host 0.0.0.0 --port 8000
```

Note: browsers only expose camera APIs (`navigator.mediaDevices`) on secure
contexts, so use the HTTPS form for the client's camera features.
