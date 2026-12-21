"""Streaming DiLoCo coordinator and asynchronous worker over LAN or Tailscale.

Pure stdlib HTTP/1.1 + numpy + ml_dtypes so zero extra Python dependencies are required.
Wire-compatible with rust/src/diloco.rs.
"""
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import queue
import socket
import sys
import threading
import time
from urllib import error as urllib_error
from urllib import request as urllib_request

from ml_dtypes import bfloat16
import numpy as np


MAX_BODY_BYTES = 256 * 1024 * 1024


def fragment_range(trainable_count, fragments, index):
    """Return (offset, length) for one fragment partitioning trainable_count evenly."""
    if fragments < 1 or not 0 <= index < fragments or trainable_count < fragments:
        raise ValueError("Invalid fragment partition arguments")
    base, remainder = divmod(trainable_count, fragments)
    offset = index * base + min(index, remainder)
    length = base + (1 if index < remainder else 0)
    return offset, length


def effective_fragments(trainable_count, sync_every, requested):
    """Clamp requested fragment count to sync interval and parameter count."""
    return max(1, min(int(requested), int(sync_every), int(trainable_count)))


def trigger_fragment(step, sync_every, fragments):
    """Return the fragment index scheduled for synchronization on local step, or None."""
    if step < 1 or sync_every < 1 or fragments < 1:
        return None
    if sync_every < fragments:
        if step % sync_every != 0:
            return None
        return ((step // sync_every) - 1) % fragments
    cycle_position = ((step - 1) % sync_every) + 1
    for fragment_index in range(fragments):
        if ((fragment_index + 1) * sync_every) // fragments == cycle_position:
            return fragment_index
    return None


def model_fingerprint(dims, targets, alpha):
    """Compute a canonical SHA-256 fingerprint shared byte-for-byte with Rust."""
    payload = {
        "alpha": float(alpha),
        "dims": [int(value) for value in dims],
        "targets": [str(target) for target in targets],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf8")
    return hashlib.sha256(canonical).hexdigest()


def encode_tensor(array, quant):
    """Serialize a 1D finite float32 tensor as little-endian bf16 or fp32 bytes."""
    values = np.ascontiguousarray(array, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("Expected a 1D tensor for DiLoCo transfer")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite tensor cannot be transferred")
    if quant == "bf16":
        return np.asarray(values, dtype=bfloat16).tobytes()
    if quant == "fp32":
        return np.asarray(values, dtype="<f4").tobytes()
    raise ValueError(f"Unsupported DiLoCo quantization: {quant}")


def decode_tensor(raw_bytes, count, quant):
    """Deserialize little-endian bf16 or fp32 bytes into a finite 1D float32 array."""
    if quant == "bf16":
        expected = count * 2
        if len(raw_bytes) != expected:
            raise ValueError(f"Expected {expected} bf16 bytes, got {len(raw_bytes)}")
        decoded = np.frombuffer(raw_bytes, dtype=bfloat16).astype(np.float32).copy()
    elif quant == "fp32":
        expected = count * 4
        if len(raw_bytes) != expected:
            raise ValueError(f"Expected {expected} fp32 bytes, got {len(raw_bytes)}")
        decoded = np.frombuffer(raw_bytes, dtype="<f4").astype(np.float32).copy()
    else:
        raise ValueError(f"Unsupported DiLoCo quantization: {quant}")
    if not np.isfinite(decoded).all():
        raise ValueError("Received nonfinite tensor values")
    return decoded


def resolve_token(explicit_token):
    """Resolve optional auth token from CLI argument or SWAGE_DILOCO_TOKEN env var."""
    if explicit_token:
        return explicit_token
    env_token = os.environ.get("SWAGE_DILOCO_TOKEN", "")
    return env_token if env_token else None


def _tokens_match(provided, expected):
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf8"), expected.encode("utf8"))


def parse_bind_address(bind_text):
    """Parse host:port bind string into (host, port)."""
    host, separator, port_text = bind_text.rpartition(":")
    if not separator or not host:
        raise ValueError(f"Expected host:port bind address, got '{bind_text}'")
    port = int(port_text)
    if not 0 <= port <= 65535:
        raise ValueError(f"Invalid port {port}")
    return host.strip("[]"), port


class ProtocolError(Exception):
    """HTTP-mapped protocol error raised by DilocoState."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


class _FragmentRound:
    def __init__(self):
        self.condition = threading.Condition()
        self.round_id = 0
        self.pending = []
        self.completed = {}


class DilocoState:
    """Thread-safe Outer Nesterov Momentum parameter server for Streaming DiLoCo."""

    def __init__(self, expected_workers=1, fragments=4, outer_lr=0.7, outer_momentum=0.9,
                 quorum=1, staleness_decay=0.0, token=None):
        if expected_workers < 1:
            raise ValueError("expected_workers must be positive")
        if fragments < 0:
            raise ValueError("fragments must be nonnegative")
        if not (math.isfinite(outer_lr) and outer_lr > 0.0):
            raise ValueError("outer_lr must be finite and positive")
        if not (math.isfinite(outer_momentum) and 0.0 <= outer_momentum < 1.0):
            raise ValueError("outer_momentum must lie in [0, 1)")
        if quorum < 1:
            raise ValueError("quorum must be positive")
        if not (math.isfinite(staleness_decay) and staleness_decay >= 0.0):
            raise ValueError("staleness_decay must be finite and nonnegative")
        self.expected_workers = int(expected_workers)
        self.configured_fragments = int(fragments)
        self.outer_lr = float(outer_lr)
        self.outer_momentum = float(outer_momentum)
        self.quorum = int(quorum)
        self.staleness_decay = float(staleness_decay)
        self.token = token if token else None
        self.lock = threading.Lock()
        self.theta = None
        self.momentum = None
        self.trainable_count = 0
        self.fingerprint = None
        self.fragments = 0
        self.versions = []
        self.rounds = []
        self.workers = []
        self.total_syncs = 0
        self.total_bytes_in = 0
        self.total_bytes_out = 0

    def register(self, worker_name, trainable_count, fingerprint, requested_fragments, initial_weights):
        if trainable_count < 1 or initial_weights.shape != (trainable_count,):
            raise ProtocolError(400, "Invalid initial trainable weight shape")
        if not np.isfinite(initial_weights).all():
            raise ProtocolError(400, "Initial trainable weights must be finite")
        with self.lock:
            if self.theta is None:
                self.trainable_count = int(trainable_count)
                self.fingerprint = str(fingerprint)
                self.fragments = (
                    max(1, min(self.configured_fragments, self.trainable_count))
                    if self.configured_fragments > 0
                    else max(1, min(int(requested_fragments), self.trainable_count))
                )
                self.theta = np.asarray(initial_weights, dtype=np.float32).copy()
                self.momentum = np.zeros(self.trainable_count, dtype=np.float32)
                self.versions = [0] * self.fragments
                self.rounds = [_FragmentRound() for _ in range(self.fragments)]
            else:
                if int(trainable_count) != self.trainable_count:
                    raise ProtocolError(
                        409,
                        f"Trainable parameter mismatch: worker={trainable_count}, coordinator={self.trainable_count}",
                    )
                if str(fingerprint) != self.fingerprint:
                    raise ProtocolError(409, "Model fingerprint mismatch with coordinator")
            worker_id = len(self.workers)
            shard_count = max(1, self.expected_workers)
            shard_index = worker_id % shard_count
            self.workers.append({
                "worker_id": worker_id,
                "name": str(worker_name),
                "shard_index": shard_index,
                "shard_count": shard_count,
                "syncs": 0,
            })
            return (
                worker_id,
                shard_index,
                shard_count,
                self.fragments,
                list(self.versions),
                self.theta.copy(),
            )

    def _apply_nesterov_locked(self, fragment_index, gradient):
        offset, length = fragment_range(self.trainable_count, self.fragments, fragment_index)
        momentum_slice = self.momentum[offset:offset + length]
        theta_slice = self.theta[offset:offset + length]
        momentum_slice *= self.outer_momentum
        momentum_slice += gradient
        theta_slice -= self.outer_lr * (gradient + self.outer_momentum * momentum_slice)
        if not np.isfinite(theta_slice).all():
            raise ProtocolError(400, "Outer Nesterov update produced nonfinite weights")
        self.versions[fragment_index] += 1
        self.total_syncs += 1
        return theta_slice.copy(), self.versions[fragment_index]

    def apply_sync(self, worker_id, fragment_index, base_version, delta, steps,
                   bytes_in=0, quant="bf16"):
        if not (0 <= fragment_index < self.fragments):
            raise ProtocolError(400, f"Invalid fragment index {fragment_index}")
        if not (0 <= worker_id < len(self.workers)):
            raise ProtocolError(400, f"Unknown worker_id {worker_id}")
        offset, length = fragment_range(self.trainable_count, self.fragments, fragment_index)
        if delta.shape != (length,) or not np.isfinite(delta).all():
            raise ProtocolError(400, "Invalid or nonfinite fragment delta")
        bytes_out = length * (2 if quant == "bf16" else 4)
        if self.quorum <= 1:
            with self.lock:
                staleness = max(0, self.versions[fragment_index] - int(base_version))
                weight = 1.0 / (1.0 + self.staleness_decay * staleness)
                gradient = np.asarray(delta, dtype=np.float32) * float(weight)
                updated_slice, new_version = self._apply_nesterov_locked(fragment_index, gradient)
                self.workers[worker_id]["syncs"] += 1
                self.total_bytes_in += int(bytes_in)
                self.total_bytes_out += bytes_out
                return updated_slice, new_version, staleness, 0.0

        fragment_round = self.rounds[fragment_index]
        started = time.perf_counter()
        with fragment_round.condition:
            my_round = fragment_round.round_id
            with self.lock:
                staleness = max(0, self.versions[fragment_index] - int(base_version))
                weight = 1.0 / (1.0 + self.staleness_decay * staleness)
                self.workers[worker_id]["syncs"] += 1
                self.total_bytes_in += int(bytes_in)
                self.total_bytes_out += bytes_out
            fragment_round.pending.append((float(weight), np.asarray(delta, dtype=np.float32)))
            if len(fragment_round.pending) >= self.quorum:
                total_weight = sum(item[0] for item in fragment_round.pending)
                combined = np.zeros(length, dtype=np.float32)
                for item_weight, item_delta in fragment_round.pending:
                    combined += item_delta * (item_weight / total_weight)
                with self.lock:
                    updated_slice, new_version = self._apply_nesterov_locked(fragment_index, combined)
                fragment_round.pending.clear()
                fragment_round.completed[my_round] = (updated_slice, new_version)
                fragment_round.round_id += 1
                if len(fragment_round.completed) > 16:
                    oldest = my_round - 16
                    fragment_round.completed.pop(oldest, None)
                fragment_round.condition.notify_all()
            else:
                while my_round not in fragment_round.completed:
                    fragment_round.condition.wait(timeout=30.0)
                updated_slice, new_version = fragment_round.completed[my_round]
        wait_ms = (time.perf_counter() - started) * 1000.0
        return updated_slice.copy(), new_version, staleness, wait_ms

    def health(self):
        with self.lock:
            return {
                "ok": True,
                "workers": len(self.workers),
                "expected_workers": self.expected_workers,
                "trainable_count": self.trainable_count,
                "fragments": self.fragments,
                "quorum": self.quorum,
                "outer_lr": self.outer_lr,
                "outer_momentum": self.outer_momentum,
                "versions": list(self.versions),
                "total_syncs": self.total_syncs,
                "total_bytes_in": self.total_bytes_in,
                "total_bytes_out": self.total_bytes_out,
            }


def _make_handler(state, server_ref, quiet=False):
    class DilocoHandler(BaseHTTPRequestHandler):
        def log_message(self, format_text, *arguments):
            del format_text, arguments

        def _send_json(self, status, payload):
            body = json.dumps(payload).encode("utf8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_binary(self, status, body, headers):
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            for header_name, header_value in headers.items():
                self.send_header(header_name, str(header_value))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self):
            length_text = self.headers.get("Content-Length")
            if length_text is None:
                raise ProtocolError(400, "Missing Content-Length header")
            content_length = int(length_text)
            if not 0 <= content_length <= MAX_BODY_BYTES:
                raise ProtocolError(400, "Invalid Content-Length")
            return self.rfile.read(content_length)

        def _authorized(self):
            provided = self.headers.get("X-Swage-Token")
            if not _tokens_match(provided, state.token):
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return False
            return True

        def do_GET(self):
            if self.path == "/health":
                if not self._authorized():
                    return
                self._send_json(200, state.health())
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self):
            if not self._authorized():
                return
            try:
                if self.path == "/shutdown":
                    self._send_json(200, {"ok": True, "stopping": True})
                    threading.Thread(target=server_ref[0].shutdown, daemon=True).start()
                    return
                body = self._read_body()
                if self.path == "/register":
                    worker_name = self.headers.get("X-Swage-Worker", "worker")
                    trainable_count = int(self.headers["X-Swage-Trainable"])
                    fingerprint = self.headers["X-Swage-Fingerprint"]
                    requested_fragments = int(self.headers.get("X-Swage-Fragments", "4"))
                    quant = self.headers.get("X-Swage-Quant", "bf16").lower()
                    initial_weights = decode_tensor(body, trainable_count, quant)
                    worker_id, shard_index, shard_count, fragments, versions, theta = state.register(
                        worker_name, trainable_count, fingerprint, requested_fragments, initial_weights
                    )
                    response_body = encode_tensor(theta, quant)
                    if not quiet:
                        print(
                            f"[diloco] Worker {worker_id} ({worker_name}) registered: "
                            f"shard {shard_index}/{shard_count}, {trainable_count} params, {fragments} fragments.",
                            file=sys.stderr,
                            flush=True,
                        )
                    self._send_binary(200, response_body, {
                        "X-Swage-Worker-Id": worker_id,
                        "X-Swage-Shard-Index": shard_index,
                        "X-Swage-Shard-Count": shard_count,
                        "X-Swage-Fragments": fragments,
                        "X-Swage-Versions": ",".join(str(value) for value in versions),
                        "X-Swage-Quant": quant,
                    })
                    return
                if self.path == "/sync":
                    worker_id = int(self.headers["X-Swage-Worker-Id"])
                    fragment_index = int(self.headers["X-Swage-Fragment"])
                    base_version = int(self.headers["X-Swage-Base-Version"])
                    steps = int(self.headers.get("X-Swage-Steps", "1"))
                    quant = self.headers.get("X-Swage-Quant", "bf16").lower()
                    _, expected_length = fragment_range(state.trainable_count, state.fragments, fragment_index)
                    delta = decode_tensor(body, expected_length, quant)
                    updated_slice, new_version, staleness, wait_ms = state.apply_sync(
                        worker_id, fragment_index, base_version, delta, steps,
                        bytes_in=len(body), quant=quant,
                    )
                    response_body = encode_tensor(updated_slice, quant)
                    if not quiet:
                        print(
                            f"[diloco] sync w={worker_id} frag={fragment_index}/{state.fragments} "
                            f"v={base_version}->{new_version} stale={staleness} "
                            f"bytes={len(body)}/{len(response_body)} wait={wait_ms:.1f}ms",
                            file=sys.stderr,
                            flush=True,
                        )
                    self._send_binary(200, response_body, {
                        "X-Swage-Fragment": fragment_index,
                        "X-Swage-Version": new_version,
                        "X-Swage-Staleness": staleness,
                        "X-Swage-Wait-Ms": f"{wait_ms:.3f}",
                        "X-Swage-Quant": quant,
                    })
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})
            except ProtocolError as error:
                self._send_json(error.status, {"ok": False, "error": error.message})
            except (KeyError, ValueError) as error:
                self._send_json(400, {"ok": False, "error": str(error)})

    return DilocoHandler


class DilocoCoordinator:
    """Runnable Streaming DiLoCo HTTP coordinator."""

    def __init__(self, bind="127.0.0.1:7842", expected_workers=1, fragments=4,
                 outer_lr=0.7, outer_momentum=0.9, quorum=1, staleness_decay=0.0,
                 token=None, quiet=False):
        host, port = parse_bind_address(bind)
        self.state = DilocoState(
            expected_workers=expected_workers,
            fragments=fragments,
            outer_lr=outer_lr,
            outer_momentum=outer_momentum,
            quorum=quorum,
            staleness_decay=staleness_decay,
            token=token,
        )
        server_ref = [None]
        handler = _make_handler(self.state, server_ref, quiet=quiet)
        self.server = ThreadingHTTPServer((host, port), handler)
        self.server.daemon_threads = True
        server_ref[0] = self.server
        self.thread = None

    @property
    def address(self):
        return self.server.server_address

    @property
    def url(self):
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def serve_forever(self):
        self.server.serve_forever()

    def start_background(self):
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def shutdown(self):
        self.server.shutdown()
        self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5.0)
            self.thread = None


class DilocoWorker:
    """Streaming DiLoCo worker with non-blocking background fragment sync."""

    def __init__(self, url, sync_every=50, fragments=4, alpha=0.5, quant="bf16",
                 overlap=True, token=None, worker_name=None, timeout_s=120.0):
        if sync_every < 1:
            raise ValueError("--diloco-sync-every must be positive")
        if fragments < 1:
            raise ValueError("--diloco-fragments must be positive")
        if not (math.isfinite(alpha) and 0.0 < alpha <= 1.0):
            raise ValueError("--diloco-alpha must lie in (0, 1]")
        if quant not in ("bf16", "fp32"):
            raise ValueError("--diloco-quant must be bf16 or fp32")
        self.url = url.rstrip("/")
        self.sync_every = int(sync_every)
        self.requested_fragments = int(fragments)
        self.alpha = float(alpha)
        self.quant = quant
        self.overlap = bool(overlap)
        self.token = token if token else None
        self.worker_name = worker_name or socket.gethostname()
        self.timeout_s = float(timeout_s)
        self.worker_id = -1
        self.shard_index = 0
        self.shard_count = 1
        self.trainable_count = 0
        self.fragments = 1
        self.anchors = []
        self.versions = []
        self.last_sync_step = []
        self.in_flight = set()
        self.job_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.io_thread = None
        self.syncs = 0
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.total_sync_ms = 0.0
        self.overlap_saved_ms = 0.0

    def _headers(self, extra):
        headers = {"Content-Type": "application/octet-stream", **extra}
        if self.token:
            headers["X-Swage-Token"] = self.token
        return headers

    def _post_binary(self, path, body, extra_headers):
        request = urllib_request.Request(
            f"{self.url}{path}",
            data=body,
            headers=self._headers(extra_headers),
            method="POST",
        )
        try:
            with urllib_request.urlopen(request, timeout=self.timeout_s) as response:
                return response.read(), dict(response.headers.items())
        except urllib_error.HTTPError as error:
            detail = error.read().decode("utf8", errors="replace")
            raise RuntimeError(f"DiLoCo coordinator {path} failed ({error.code}): {detail}") from error

    def _header_value(self, headers, name, default=None):
        lowered = name.lower()
        for key, value in headers.items():
            if key.lower() == lowered:
                return value
        return default

    def register(self, engine, fingerprint):
        self.trainable_count = engine.count
        initial = engine.read_trainable_slice(0, self.trainable_count)
        payload = encode_tensor(initial, self.quant)
        response_body, headers = self._post_binary("/register", payload, {
            "X-Swage-Worker": self.worker_name,
            "X-Swage-Trainable": str(self.trainable_count),
            "X-Swage-Fingerprint": fingerprint,
            "X-Swage-Fragments": str(self.requested_fragments),
            "X-Swage-Quant": self.quant,
        })
        self.worker_id = int(self._header_value(headers, "X-Swage-Worker-Id"))
        self.shard_index = int(self._header_value(headers, "X-Swage-Shard-Index"))
        self.shard_count = int(self._header_value(headers, "X-Swage-Shard-Count"))
        coordinator_fragments = int(self._header_value(headers, "X-Swage-Fragments"))
        self.fragments = max(1, min(coordinator_fragments, self.trainable_count))
        version_text = self._header_value(headers, "X-Swage-Versions", "")
        self.versions = [int(item) for item in version_text.split(",") if item != ""]
        if len(self.versions) != self.fragments:
            self.versions = [0] * self.fragments
        canonical = decode_tensor(response_body, self.trainable_count, self.quant)
        engine.write_trainable_slice(canonical, 0)
        self.anchors = []
        for fragment_index in range(self.fragments):
            offset, length = fragment_range(self.trainable_count, self.fragments, fragment_index)
            self.anchors.append(canonical[offset:offset + length].copy())
        self.last_sync_step = [0] * self.fragments
        self.bytes_sent += len(payload)
        self.bytes_recv += len(response_body)
        if self.overlap and self.io_thread is None:
            self.io_thread = threading.Thread(target=self._io_loop, daemon=True)
            self.io_thread.start()
        return self.shard_index, self.shard_count

    def _run_sync_request(self, fragment_index, base_version, delta, steps):
        payload = encode_tensor(delta, self.quant)
        started = time.perf_counter()
        response_body, headers = self._post_binary("/sync", payload, {
            "X-Swage-Worker-Id": str(self.worker_id),
            "X-Swage-Fragment": str(fragment_index),
            "X-Swage-Base-Version": str(base_version),
            "X-Swage-Steps": str(steps),
            "X-Swage-Quant": self.quant,
        })
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _, expected_length = fragment_range(self.trainable_count, self.fragments, fragment_index)
        updated_global = decode_tensor(response_body, expected_length, self.quant)
        new_version = int(self._header_value(headers, "X-Swage-Version"))
        return updated_global, new_version, len(payload), len(response_body), elapsed_ms

    def _io_loop(self):
        while True:
            job = self.job_queue.get()
            if job is None:
                return
            fragment_index, base_version, delta, steps, submitted_step = job
            try:
                result = self._run_sync_request(fragment_index, base_version, delta, steps)
                self.result_queue.put((fragment_index, submitted_step, result, None))
            except Exception as error:
                self.result_queue.put((fragment_index, submitted_step, None, error))

    def _apply_result(self, engine, fragment_index, submitted_step, current_step, result, error):
        self.in_flight.discard(fragment_index)
        if error is not None:
            raise error
        updated_global, new_version, sent_bytes, recv_bytes, elapsed_ms = result
        offset, length = fragment_range(self.trainable_count, self.fragments, fragment_index)
        overlapped = current_step > submitted_step
        if overlapped and self.alpha < 1.0:
            current_slice = engine.read_trainable_slice(offset, length)
            blended = (1.0 - self.alpha) * current_slice + self.alpha * updated_global
            engine.write_trainable_slice(blended, offset)
        else:
            engine.write_trainable_slice(updated_global, offset)
        self.anchors[fragment_index] = updated_global.copy()
        self.versions[fragment_index] = new_version
        self.syncs += 1
        self.bytes_sent += sent_bytes
        self.bytes_recv += recv_bytes
        self.total_sync_ms += elapsed_ms
        if overlapped:
            self.overlap_saved_ms += elapsed_ms

    def _harvest_ready(self, engine, current_step):
        while True:
            try:
                fragment_index, submitted_step, result, error = self.result_queue.get_nowait()
            except queue.Empty:
                return
            self._apply_result(engine, fragment_index, submitted_step, current_step, result, error)

    def _wait_one(self, engine, current_step):
        fragment_index, submitted_step, result, error = self.result_queue.get()
        self._apply_result(engine, fragment_index, submitted_step, current_step, result, error)

    def after_step(self, engine, local_step):
        self._harvest_ready(engine, local_step)
        fragment_index = trigger_fragment(local_step, self.sync_every, self.fragments)
        if fragment_index is None:
            return
        while fragment_index in self.in_flight:
            self._wait_one(engine, local_step)
        offset, length = fragment_range(self.trainable_count, self.fragments, fragment_index)
        local_slice = engine.read_trainable_slice(offset, length)
        delta = self.anchors[fragment_index] - local_slice
        steps = max(1, local_step - self.last_sync_step[fragment_index])
        self.last_sync_step[fragment_index] = local_step
        if self.overlap:
            self.in_flight.add(fragment_index)
            self.job_queue.put((fragment_index, self.versions[fragment_index], delta, steps, local_step))
        else:
            result = self._run_sync_request(fragment_index, self.versions[fragment_index], delta, steps)
            self._apply_result(engine, fragment_index, local_step, local_step, result, None)

    def flush(self, engine, current_step=0):
        while self.in_flight:
            self._wait_one(engine, current_step)
        return self.summary()

    def summary(self):
        return {
            "worker_id": self.worker_id,
            "shard_index": self.shard_index,
            "shard_count": self.shard_count,
            "fragments": self.fragments,
            "quant": self.quant,
            "overlap": self.overlap,
            "syncs": self.syncs,
            "bytes_sent": self.bytes_sent,
            "bytes_recv": self.bytes_recv,
            "total_sync_ms": round(self.total_sync_ms, 3),
            "overlap_saved_ms": round(self.overlap_saved_ms, 3),
        }

    def close(self):
        if self.io_thread is not None:
            self.job_queue.put(None)
            self.io_thread.join(timeout=5.0)
            self.io_thread = None


def serve_coordinator(bind="127.0.0.1:7842", expected_workers=1, fragments=4,
                      outer_lr=0.7, outer_momentum=0.9, quorum=1,
                      staleness_decay=0.0, token=None):
    """Run the Streaming DiLoCo HTTP coordinator until interrupted or /shutdown."""
    resolved_token = resolve_token(token)
    coordinator = DilocoCoordinator(
        bind=bind,
        expected_workers=expected_workers,
        fragments=fragments,
        outer_lr=outer_lr,
        outer_momentum=outer_momentum,
        quorum=quorum,
        staleness_decay=staleness_decay,
        token=resolved_token,
    )
    print(
        f"[diloco] Coordinator listening on {coordinator.url} "
        f"(workers={expected_workers}, fragments={fragments}, quorum={quorum}, "
        f"outer_lr={outer_lr}, outer_momentum={outer_momentum}, auth={'on' if resolved_token else 'off'}).",
        file=sys.stderr,
        flush=True,
    )
    print(
        f"[diloco] Start workers with: swage-cuda train <base> <train> <valid> <out> "
        f"--fit --rank 16 --diloco {coordinator.url}",
        file=sys.stderr,
        flush=True,
    )
    try:
        coordinator.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        coordinator.shutdown()
