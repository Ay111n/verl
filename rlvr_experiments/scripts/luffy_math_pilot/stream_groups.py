"""Stream complete rollout groups between two GPUs that share one policy version."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from pathlib import Path
from queue import Queue

from scripts.luffy_knowledge_388.streaming import stream_generate
from scripts.same_source_dpo_316.paired_dpo import save, sha


def publish_groups(llm, prompts, params, lora, request, lane, digest, record):
    rows = request["prompts"]
    size = request["stream_group_size"]
    assert size > 0 and request["return_logprobs"] and len(rows) == len(prompts) and len(rows) % size == 0
    uids = [row["id"] for row in rows[::size]]
    assert len(set(uids)) == len(uids)
    assert all(row["id"] == uids[i // size] and row["rollout_index"] == i % size for i, row in enumerate(rows))
    rid = request["request_id"]
    spool = lane / (rid + ".groups")
    spool.mkdir(exist_ok=True)
    groups = [[None] * size for _ in uids]
    hashes = {}
    start = time.monotonic()

    def completed(index, output):
        group, rep = divmod(index, size)
        slots = groups[group]
        assert slots[rep] is None
        slots[rep] = record(rows[index], output, True)
        if all(item is not None for item in slots):
            path = spool / f"group-{group:03d}.json"
            save(path, dict(request_id=rid, adapter_sha256=digest, uid=uids[group], records=slots))
            hashes[str(group)] = sha(path)
            groups[group] = []  # The immutable file now owns this group.

    stream_generate(llm, prompts, params, lora, completed)
    assert len(hashes) == len(uids)
    return dict(group_sha256=hashes, generated=len(rows), generation_window_monotonic=[start, time.monotonic()])


def generate_online_groups(batch, data, cfg, workers, tag, adapter, digest, cursor, stage):
    from sampling import rollout_prompts, sync, validate_rollout

    assert len(workers) == 1
    lane = Path(workers[0])
    times = dict(sync_seconds=sync(workers, tag, adapter, digest))
    prompts = rollout_prompts(batch, data, cfg, cursor, stage)
    size = cfg["rollouts_per_question"]
    rid = tag + "-gen-w0-r0"
    request = dict(request_id=rid, mode="generate", preload_adapter=True, stream_group_size=size,
                   adapter=str(adapter), adapter_sha256=digest, prompts=prompts, return_logprobs=True,
                   **{key: cfg[key] for key in ("temperature", "top_p", "top_k", "max_new_tokens")})
    response = lane / (rid + ".response.json")
    spool = lane / (rid + ".groups")

    def read_ack():
        ack = json.loads(response.read_bytes())
        if "error" in ack:
            raise RuntimeError(ack["error"])
        assert ack["request_id"] == rid and ack["adapter_sha256"] == digest
        return ack

    def ready_groups():
        path = lane / (rid + ".request.json")
        if path.exists():
            assert json.loads(path.read_bytes()) == request
        else:
            save(path, request)
        deadline = time.monotonic() + 1800
        pending = set(range(len(batch)))
        verified = {}
        ack = None
        while pending:
            if ack is None and response.is_file():
                ack = read_ack()
            ready = []
            for i in pending:
                file = spool / f"group-{i:03d}.json"
                if file.is_file():
                    ready.append((file.stat().st_mtime_ns, i, file))
            if not ready:
                if ack is not None:
                    raise RuntimeError(f"{rid} is complete but missing groups {sorted(pending)}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{rid} outstanding groups: {sorted(pending)}")
                time.sleep(.1)
                continue
            for _, i, file in sorted(ready):
                payload = file.read_bytes()
                verified[str(i)] = hashlib.sha256(payload).hexdigest()
                obj = json.loads(payload)
                assert (obj["request_id"], obj["uid"], obj["adapter_sha256"]) == (rid, batch[i], digest)
                rows = obj["records"]
                for actual, expected in zip(rows, prompts[i*size:(i+1)*size], strict=True):
                    validate_rollout(actual, expected)
                pending.remove(i)
                yield batch[i], rows
        while ack is None:
            if response.is_file():
                ack = read_ack()
            elif time.monotonic() >= deadline:
                raise TimeoutError(rid + " final acknowledgement")
            else:
                time.sleep(.1)
        assert ack["group_sha256"] == verified and ack["generated"] == len(prompts)
        begin, end = ack["generation_window_monotonic"]
        times.update(generation_window_monotonic=[begin, end], generation_seconds=end-begin,
                     worker_seconds=[ack["elapsed_seconds"]])

    return ready_groups(), times


def generate_parallel_groups(batch, data, cfg, workers, tag, adapter, digest, cursor, stage):
    """Stream complete groups from multiple replicas before one optimizer step."""
    if not 1 <= len(workers) <= len(batch):
        raise ValueError("Each sampler must receive at least one question")
    if len(workers) == 1:
        return generate_online_groups(batch, data, cfg, workers, tag, adapter, digest, cursor, stage)

    # At most one batch fits in this queue. Producers can finish if the consumer fails.
    events = Queue()
    times = {}

    def produce(index, lane):
        questions = batch[index::len(workers)]
        groups, timing = generate_online_groups(questions, data, cfg, [lane], f"{tag}-lane{index}",
                                                adapter, digest, cursor, stage)
        for item in groups:
            events.put(("group", item))
        return timing

    def ready_groups():
        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            jobs = [pool.submit(produce, i, lane) for i, lane in enumerate(workers)]
            for job in jobs:
                job.add_done_callback(lambda completed: events.put(("finished", completed)))
            remaining = len(jobs)
            while remaining:
                kind, value = events.get()
                if kind == "group":
                    yield value
                else:
                    value.result()  # Verify every replica's final acknowledgement before opt.step().
                    remaining -= 1
            lane_times = [job.result() for job in jobs]
        begin = min(t["generation_window_monotonic"][0] for t in lane_times)
        end = max(t["generation_window_monotonic"][1] for t in lane_times)
        times.update(sync_seconds=max(t["sync_seconds"] for t in lane_times),
                     generation_window_monotonic=[begin, end], generation_seconds=end-begin,
                     worker_seconds=[t["worker_seconds"][0] for t in lane_times])

    return ready_groups(), times
