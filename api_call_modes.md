# LLM API Call Modes: Successive vs Concurrent vs Batch

When to use successive (serial), concurrent (parallel), or batch (async/offline) API calls across Gemini, Anthropic, OpenAI, and Together APIs.

## Quick Definitions

- **Successive (serial)**: Send one request at a time, wait for the response, then send the next.
- **Concurrent (parallel)**: Send multiple in-flight requests at once (async or threads).
- **Batch (async/offline)**: Submit many requests as a single batch job and retrieve results later.

## When To Use Each Mode

### Successive (Serial)

**Use when**
- You need strict ordering/each response depends on the previous one.
- Debugging prompts or validating new models.
- You are near rate limits and want simplicity.

**Pros**
- Simplest to implement and reason about.
- Lowest risk of rate limit errors.
- Easy to reproduce and log.

**Cons**
- Lowest throughput and highest end-to-end latency for large workloads.
- Underutilizes available rate limits.
- Slowest.

### Concurrent (Parallel)

**Use when**
- You have independent requests and want faster total runtime (each request is stateless).
- Latency matters but you still need immediate responses.
- You can tolerate partial failures and retry logic.

**Pros**
- Much higher throughput (note: does not improve price from serial; same per-token)
- Better latency for large request sets.
- Lets you saturate per-minute token and request limits.

**Cons**
- Requires concurrency control and retry logic.
- More likely to hit rate limits if not throttled.
- Harder to debug and trace individual failures.

### Batch (Async/Offline)

**Use when**
- You do not need immediate responses and can wait for results (most APIs say around 24 hour max turnaround time but this is a conservative max and it is usually done much quicker).
- You are running large evaluations or offline processing.
- Cost reduction matters more than latency.

**Pros**
- Usually cheaper than real-time calls (serial or parallel) by up to 50%.
- Designed for very large volumes.
- Often comes with separate batch rate limit pools.

**Cons**
- Not real-time; completion can take hours.
- More steps: prepare input files, submit job, poll, download results.
- Result ordering is not always guaranteed/consistent.
- Debugging is less straightforward.

## Provider Notes: Batch APIs

### OpenAI

- **Batch API** supports async processing with a 24-hour completion window.
- **Cost** is discounted vs synchronous calls significantly.
- **Limits** include a maximum of 50,000 requests per batch and a 200 MB batch input file size.
- **Rate limits** are separate from real-time rate limits.
- **Endpoints** for batch include responses/chat/embeddings/moderations (check current model).

### Anthropic (Claude)

- **Message Batches API** processes many Messages API requests asynchronously.
- **Cost** is discounted vs synchronous calls significantly.
- **Completion window** can be up to 24 hours.
- **Limits** include up to 100,000 requests per batch and 256 MB total size.
- **Results** are returned as JSONL and are not guaranteed to be in request order.
- **Batch rate limits** are separate and have their own queue limits.

### Google Gemini

- **Batch API** is for large-scale async requests with a target 24-hour turnaround.
- **Cost** is discounted up to ~50% vs standard requests based on the model and tier.
- **Submission** supports inline request lists (under 20 MB total) or JSONL files for larger batches.

### Together

- TogetherAI is a cloud platform that hosts many open‑source/open‑weight models.
- Performance and price vary by model and tier.
- **Batch API** offers async processing, with discounts available for selected models.
- **Limits** include up to 50,000 requests per batch and 100 MB input file size.
- **Rate limits** are separate from real-time pools, with large enqueued token limits per model.

## Code Snippets

### 1) Successive (Serial) Requests (Provider-Agnostic)

```python
for item in items:
    resp = call_provider(item)  # sync SDK call (any provider)
    handle(resp)
```

### 2) Concurrent Requests With Backpressure (Python asyncio)

```python
import asyncio

# SEM limits how many requests can be in-flight at once.
# If you see 429s, lower this; if you have headroom, raise it.
SEM = asyncio.Semaphore(8)  # tune to your RPM/TPM limits

async def call_one(item):
    # Wait here if too many requests are already running.
    # This keeps at most 8 requests running at the same time.
    async with SEM:
        return await call_provider_async(item)

async def main(items):
    tasks = [asyncio.create_task(call_one(i)) for i in items]
    for coro in asyncio.as_completed(tasks):
        resp = await coro
        handle(resp)

asyncio.run(main(items))
```

### 3) OpenAI Batch API (Upload JSONL + Create Batch + Poll)

```python
from openai import OpenAI

client = OpenAI()  # set OPENAI_API_KEY in env

# build JSONL (one request per line)
import json
requests = [
    {
        "custom_id": "req-1",
        "method": "POST",
        "url": "/v1/responses",
        "body": {
            "model": "<OPENAI_MODEL>",
            "input": [{"role": "user", "content": "<content>"}],
            "max_output_tokens": 200,
        },
    }
]
with open("batch_input.jsonl", "w", encoding="utf-8") as f:
    for r in requests:
        f.write(json.dumps(r) + "\n")

# upload JSONL
with open("batch_input.jsonl", "rb") as f:
    uploaded = client.files.create(file=f, purpose="batch")

# create batch
batch = client.batches.create(
    input_file_id=uploaded.id,
    endpoint="/v1/responses",
    completion_window="24h",
)

# poll
while True:
    batch = client.batches.retrieve(batch.id)
    if batch.status in {"completed", "failed", "expired", "cancelled"}:
        break
    time.sleep(30)
```

### 4) Anthropic Message Batches (Create + Poll + Fetch Results)

```python
import anthropic

client = anthropic.Anthropic()  # set ANTHROPIC_API_KEY in env

# Anthropic batches accept a list of request objects directly (no JSONL required)
batch = client.beta.messages.batches.create(
    requests=[
        {
            "custom_id": "req-1",
            "params": {
                "model": "<CLAUDE_MODEL>",
                "max_tokens": 200,
                "messages": [{"role": "user", "content": "<content>"}],
            },
        }
    ]
)

while True:
    batch = client.beta.messages.batches.retrieve(batch.id)
    if batch.processing_status in {"ended", "errored", "canceled"}:
        break
    time.sleep(30)

for r in client.beta.messages.batches.results(batch.id):
    if r.result.type == "succeeded":
        print(r.result.message.content[0].text)
```

### 5) Gemini Batch API (Upload JSONL + Create Batch)

```python
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# build JSONL (one request per line)
import json
requests = [
    {
        "key": "req-1",
        "request": {
            "contents": [{"role": "user", "parts": [{"text": "<content>"}]}],
            "generation_config": {"max_output_tokens": 200},
        },
    }
]
with open("batch_input.jsonl", "w", encoding="utf-8") as f:
    for r in requests:
        f.write(json.dumps(r) + "\n")

uploaded = client.files.upload(
    file="batch_input.jsonl",
    config=types.UploadFileConfig(display_name="batch_input.jsonl", mime_type="jsonl"),
)

job = client.batches.create(
    model="<GEMINI_MODEL>",
    src=uploaded.name,
    config={"display_name": "my-batch"},
)
```

### 6) Together Batch API (Upload JSONL + Create Batch + Poll)

```python
from together import Together

client = Together(api_key=os.environ["TOGETHER_API_KEY"])

# build JSONL (one request per line)
import json
requests = [
    {
        "custom_id": "req-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "<TOGETHER_MODEL>",
            "messages": [{"role": "user", "content": "<content>"}],
            "max_tokens": 200,
        },
    }
]
with open("batch_input.jsonl", "w", encoding="utf-8") as f:
    for r in requests:
        f.write(json.dumps(r) + "\n")

file_resp = client.files.upload(
    file="batch_input.jsonl",
    purpose="batch-api",
    check=False,
)

batch = client.batches.create(
    input_file_id=file_resp.id,
    endpoint="/v1/chat/completions",
)

while True:
    batch = client.batches.retrieve(batch.id)
    if getattr(batch, "status", None) in {"COMPLETED", "FAILED", "CANCELLED"}:
        break
    time.sleep(60)
```

## Tips

- **Backpressure**: limit concurrency to avoid 429s (see code snippet 2).

- **Retry strategy**: exponential backoff for 429/5xx (retries can be a hidden cost).

  ```python
  for attempt in range(max_retries + 1):
      try:
          resp = requests.post(url, json=payload, timeout=timeout_s)
          if resp.status_code in {429, 500, 502, 503, 504}:
              raise requests.HTTPError(f"retryable status={resp.status_code}", response=resp)
          resp.raise_for_status()
          return resp.json()
      except Exception:
          if attempt >= max_retries:
              raise
          time.sleep(min(30, 2 ** attempt))
  ```

- **Idempotency**: use stable, unique `custom_id` values in batch inputs.

  ```python
  # Good: deterministic ID derived from input fields (safe for retries).
  # Avoid PII in IDs; keep them short and unique.
  custom_id = f"qid={quote_id}|prompt={prompt_type}|run={run_idx}"
  record = {
      "custom_id": custom_id,
      "method": "POST",
      "url": "/v1/<endpoint>",
      "body": {...},
  }
  ```

- **Checkpointing**: save partial results so long runs can resume.
- **Monitoring**: log request counts and timings.

  ```python
  rc = getattr(batch, "request_counts", None)
  if rc is not None:
      print(f"status={batch.status} completed={rc.completed} failed={rc.failed} total={rc.total}")
  ```

- **Terminal status checks**: poll batches via curl/CLI.

  OpenAI batch status (`GET /v1/batches/{batch_id}`):
  ```bash
  curl https://api.openai.com/v1/batches/$BATCH_ID \
    -H "Authorization: Bearer $OPENAI_API_KEY" \
    -H "Content-Type: application/json"
  ```

  Anthropic message batch status (`GET /v1/messages/batches/{message_batch_id}`):
  ```bash
  curl https://api.anthropic.com/v1/messages/batches/$MESSAGE_BATCH_ID \
    -H "x-api-key: $ANTHROPIC_API_KEY" \
    -H "anthropic-version: 2023-06-01"
  ```

  Gemini batch status (`GET /v1beta/{name=batches/*}`):
  ```bash
  BATCH_NAME="batches/123456"
  curl https://generativelanguage.googleapis.com/v1beta/$BATCH_NAME \
    -H "x-goog-api-key: $GEMINI_API_KEY" \
    -H "Content-Type: application/json"
  ```

  Together batch status (SDKs expose `get_batch` / `list_batches`; use a quick one‑liner):
  ```bash
  python - <<'PY'
  from together import Together
  client = Together()
  print(client.batches.list_batches())
  PY
  ```

- **Cost estimation**: sample 10–50 requests, compute average input/output tokens, then calculate for total volume before running the full job.
- **Concurrency limits**: start with a small `max_concurrency`, increase gradually until you see 429s or latency spikes, then back off.
- I found Gemini batching to be the slowest out of the above by far, and ended up using concurrent requests instead. With lite models, the cost tradeoff is not severe (dependent on scale). 
- `max_tokens` will be one of the biggest drivers of cost so tune carefully. 
- **Alternatives to TogetherAI: Groq, OpenRouter, Fireworks AI:** TogetherAI seems to have the largest model coverage and strongest support for large-scale and batch workloads, but can sometimes be unstable and it is important to monitor jobs closely so you can re-start them if they get stuck. Cost varies by model within each service to best to look at the pricing for an individual endpoint if doing a large scale experiment on that model, but overall Groq seems most expensive, and Together and Fireworks seem least expensive. Groq is also the fastest, followed by Fireworks, but Groq has limited batch support and the most limited model set. OpenRouter differs from all of the others because it is not a host; it routes to other providers through a unified API. This is useful because it allows for easy model switching and instead of integrating with one provider, you can switch between them. It also has automatic routing so it can pick the cheapest or fastest or most reliable model per request and reroute to another model automatically if one provider fails. This is nice because you can monitor all of these one one dashboard and one bill. However, it adds a fee to the cost and can potentially add slight extra latency.  


Made by Eliza Berman 