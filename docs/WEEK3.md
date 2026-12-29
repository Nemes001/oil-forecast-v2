# Week 3, part 1: serving the model (FastAPI + Docker)

Goal: turn the research code into a small service other programs can call, and package it so it
runs the same anywhere. Read this top to bottom once, then answer the questions at the end
*without looking*. If you can, you own this code.

```
 OFFLINE (your laptop)                     ONLINE (the service)
 ---------------------                     ---------------------------------
 prices -> train -> artifacts/   ------->  load artifacts at startup
           (slow, once)            copy    GET /forecast/latest  (fast, many times)
                                           GET /health, GET /model, POST /refresh
                          everything above the line is wrapped in a Docker image
```

## Run it

```powershell
python -m pip install -e ".[dev,serve]"
python scripts/train_forecaster.py                 # writes artifacts/vol_forecaster/ (about a minute)
python -m uvicorn oilfc.api.main:app --port 8000   # start the service
# open http://localhost:8000/docs  (interactive page, generated automatically)
python -m pytest -q                                # 56 tests, no network needed
```

Try in the browser: `/health`, `/model`, `/forecast/latest`, `/forecast/latest?alpha=0.05`
(a 95% range), and `/forecast/latest?alpha=0.9` (rejected with a 422).

## 1. Why train offline and serve online

Training takes a minute and needs the full history. A request must answer in milliseconds. So
we split the work: `scripts/train_forecaster.py` trains and **saves** a model; the API only
**loads** it and does the cheap part. The saved model is also a fixed, inspectable thing: you
can see exactly what version is live (`GET /model`).

The three artifact files (`oilfc/forecaster.py`):

| file | what it is |
|---|---|
| `model.joblib` | the fitted volatility model |
| `calibration.npy` | the last 250 out-of-sample scores `abs(return) / forecast_vol`, used to size the interval |
| `metadata.json` | config, feature names, training dates, library versions |

The calibration scores come from a walk-forward run, so every one is from a model that had not
seen that day. Using in-sample scores would make the intervals too narrow.

**Security note:** `joblib` files are Python pickles, and loading a pickle can execute code.
Only ever load artifacts you created or fully trust.

## 2. FastAPI concepts, mapped to this code (`src/oilfc/api/`)

**Path operations.** `@app.get("/health")` above a function means "when a GET request arrives
at /health, run this function and send back what it returns."

**Type hints are validation.** In `latest_forecast(state, alpha: Alpha = 0.10)`, the alias
`Alpha = Annotated[float, Query(ge=0.02, le=0.50)]` makes FastAPI reject `?alpha=abc` or
`?alpha=0.9` with HTTP 422 *before your code runs*. You wrote no `if` statements for that.

**Pydantic response models** (`schemas.py`). `response_model=ForecastResponse` is a contract:
the response must have exactly these fields and types. It also generates the `/docs` page.
Bad data fails loudly in a test instead of silently in production.

**Dependency injection** (`get_state`). Endpoints declare what they need (`state: State`) and
FastAPI supplies it. `get_state` checks that the model and prices are loaded and otherwise
answers 503. One check, reused by every endpoint, and tests can substitute fakes.

**Lifespan** (`create_app`). Code before `yield` runs once at startup: load the model, try to
refresh prices, fall back to the cache if that fails. Your first project used
`@app.on_event("startup")`, which is deprecated; lifespan replaced it.

**Why `def`, not `async def`.** Our endpoints do CPU work with no `await`. FastAPI runs plain
`def` endpoints in a thread pool so one slow request cannot freeze the server. Use `async def`
only when you actually `await` something.

**Status codes used, and why:**

| code | meaning here |
|---|---|
| 200 | success |
| 403 | wrong/missing admin token |
| 404 | `/refresh` is disabled (no token configured) |
| 422 | input failed validation (bad `alpha`) |
| 502 | we asked another service (Yahoo) and it failed |
| 503 | we are up but not ready: model or data missing |

**`/refresh` is protected** with a token and compared using `secrets.compare_digest`
(constant-time, so response timing does not leak the token). Without the protection, anyone
could make your server hammer Yahoo until it blocks you.

## 3. Testing the API without a network (`tests/test_api.py`)

`create_app(artifact_dir, price_loader, clock, admin_token)` takes its collaborators as
arguments instead of reaching out to the real world. Production passes the real ones
(`main.py`); tests pass fakes: a loader that returns synthetic prices, a fixed clock to test the
`stale` flag, a loader that raises to test failures. `TestClient` calls the app in-process, so
20 API tests finish in about a second.

Check that tests have teeth with a **mutation check**: deliberately break the code and confirm a
test fails (I did: disabling the token check, the stale flag, the alpha handling and the
interval centring each made a test fail). A test suite that never fails proves nothing.

## 4. Docker, line by line (`Dockerfile`)

An **image** is a frozen, ready-to-run filesystem plus a start command. A **container** is a
running copy of an image. Same image, same behaviour on your laptop, a server or a Space.

| line | why |
|---|---|
| `FROM python:3.12-slim` | start from an image that already has Python |
| `COPY requirements-serve.txt` then `RUN pip install -r ...` | install dependencies first, in their own **layer**. Docker caches layers, so editing code does not re-download numpy |
| `COPY src` then `RUN pip install --no-deps .` | our code changes often, so it comes after the stable layers |
| `COPY artifacts/... data/...` | the trained model and an offline price snapshot |
| `RUN useradd` / `USER app` | do not run as root; limits damage if the app is compromised |
| `ENV OILFC_...` | configuration through environment variables, so no code edits per environment |
| `HEALTHCHECK` | Docker periodically calls `/health` and marks the container unhealthy if it fails |
| `CMD uvicorn ... --port ${PORT}` | what runs at start; shell form so `${PORT}` expands |

```powershell
python scripts/train_forecaster.py           # artifacts and data/prices.parquet must exist first
docker build -t oilfc-api .
docker run --rm -p 7860:7860 oilfc-api       # then open http://localhost:7860/docs
docker ps                                    # STATUS shows (healthy) after ~30s
```

`-p 7860:7860` maps a port on your machine to one inside the container. I could not run Docker
where I built this, so the Dockerfile is **untested**. If the build fails, send me the error.

## 5. Two bugs found while building this (worth knowing)

1. **77-second startup.** Starting the real server with Yahoo unreachable stalled for 77 s,
   because the download retry logic waited 5+10+20+40 s. A health check would have killed it.
   Fix: services pass `retries=2, backoff=1.0` and fall back to the cached prices.
2. **A half-failed refresh could destroy the cache.** If OVX failed to download but WTI
   succeeded, the incomplete table was saved over the good cache. Fix: a refresh that has lost
   columns or has older data than the cache is rejected, and the cache is kept.

Both came from running the real thing and from asking "what happens when X fails?". The happy
path rarely teaches you anything.

## Check yourself (answer aloud, no peeking)

1. Why does the API load a saved model instead of training at startup or per request?
2. What does `alpha: Alpha = 0.10` do when a client sends `?alpha=0.9`, and who produces the error?
3. What problem does `get_state` solve, and what does the client see when it fails?
4. Why does `create_app` take `price_loader` and `clock` as arguments?
5. Why are the calibration scores computed from a walk-forward run and not from the final model?
6. Image vs container? Why is `requirements-serve.txt` copied before `src`?
7. Why return 502 for a failed refresh but 503 when the model is missing?
8. A teammate says "pickle files are just data". What do you tell them?

**The 60-second interview version:** "I split training from serving. A script trains a
volatility model and saves it with out-of-sample calibration scores. A FastAPI service loads
those at startup and serves a volatility forecast and a conformal price range. Inputs are
validated, responses follow a schema, failures degrade to cached data or a 503 instead of
crashing, and the whole thing is tested offline and packaged in Docker."

Part 2 next: experiment tracking with MLflow and publishing the model to the Hugging Face Hub.
