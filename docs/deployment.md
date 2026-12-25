# Serving monolingual alignment

Create one `Aligner` in each worker process after it starts. Load its model before
marking the worker ready. Reuse that instance for requests and call `close()`
during shutdown. See [MFA setup](mfa.md) for model and dictionary installation.

```python
from kaldi_rust import Aligner

with Aligner("english_us_arpa.zip", language="en", dictionary="english.dict",
             max_concurrency=2, acoustic_threads=1) as aligner:
    for audio, words in requests:
        result = aligner.align(audio, words)
        consume(result)
```

Here `requests` and `consume` stand for the service's input and output. The loop
runs serially. A threaded server can call the same instance from multiple
handlers. Use a WAV path or a nonempty, mono 16 kHz array of int16 PCM or finite
floating-point samples in [-1, 1]. Pass a sequence of words. Use `align_words`
for mixed languages or pronunciation candidate scores.

## Set capacity from measurements

- Both settings default to 1. `max_concurrency` limits active calls on one instance.
  Additional calls wait. Bound the queue and set admission deadlines in the service
  so waiting audio buffers cannot grow without limit.
- `acoustic_threads` accepts 1–32, including the caller. As a starting estimate,
  multiply workers by active calls per worker and threads per call. Compare that
  figure with the container CPU quota. Feature extraction and library threads can
  add work. Run blocking calls outside an async event loop.
- Model weights are shared within the instance. Each process has its own model
  and each request has features, graph and traceback. Limit recording length and
  transcript size. Test several long requests together before setting memory limits.
- Track queue wait, active calls, p95 latency, process RSS and CPU throttling by
  recording duration. Scale out on sustained queue growth or latency pressure.
  Allow for model startup time. Drain traffic before shutdown because `close()`
  rejects waiting and new calls, then waits for active work to finish.

See [measured latency and memory](performance.md) for a single-worker baseline.
