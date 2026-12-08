import mlx.core as mx
from mlx_engine.model_kit.batched_vision.prompt_cache.cache_store import (
    DiskPromptCacheRestorePlan,
)
from mlx_engine.model_kit.batched_vision.prompt_cache.coordinator import (
    VlmPromptCacheCoordinator,
    capture_prompt_end_state,
)
from mlx_engine.model_kit.batched_vision.prompt_cache.types import (
    LoadedDiskPromptCache,
    PromptImageSpan,
)
from mlx_vlm.models.cache import ArraysCache, KVCache, RotatingKVCache


class _FakeCacheStore:
    def __init__(self, *, disk_prefix_len: int | None = None):
        self.restore_plan = (
            None
            if disk_prefix_len is None
            else DiskPromptCacheRestorePlan(
                cached_prefix_len=disk_prefix_len,
                chunks=[],
                record_keys_by_chunk_key={},
            )
        )
        self.loaded_state = (
            None
            if disk_prefix_len is None
            else LoadedDiskPromptCache(
                cached_prefix_len=disk_prefix_len,
                prompt_cache=["disk-cache"],
            )
        )
        self.recorded_tokens = []
        self.loaded_plans = []

    def plan_longest_prefix_restore(self, prompt_input_ids, image_spans):
        return self.restore_plan

    def load_restore_plan(self, plan):
        self.loaded_plans.append(plan)
        return self.loaded_state

    def record_restore_tokens(self, *, hit_tokens: int, miss_tokens: int):
        self.recorded_tokens.append((hit_tokens, miss_tokens))
        return (
            sum(hit for hit, _miss in self.recorded_tokens),
            sum(miss for _hit, miss in self.recorded_tokens),
        )

    def can_store_records(self) -> bool:
        return True


def _coordinator(cache_store):
    enqueued_saves = []
    coordinator = VlmPromptCacheCoordinator(cache_store, enqueued_saves.append)
    return coordinator, enqueued_saves


def _kv_cache(prefix_len: int):
    cache = KVCache()
    keys = mx.arange(prefix_len, dtype=mx.float32).reshape(1, 1, prefix_len, 1)
    cache.state = (keys, keys + 1000)
    return cache


def _rotating_kv_cache(prefix_len: int, *, max_size: int):
    cache = RotatingKVCache(max_size=max_size, keep=0)
    keys = mx.arange(prefix_len, dtype=mx.float32).reshape(1, 1, prefix_len, 1)
    cache.update_and_fetch(keys, keys + 1000)
    return cache


def test_coordinator_restores_exact_hot_prefix():
    """A completed hot cache serves an immediate follow-up and preserves rope."""
    cache_store = _FakeCacheStore()
    coordinator, _ = _coordinator(cache_store)
    prompt_cache = [_kv_cache(512)]
    rope_deltas = object()

    coordinator.store_hot_prompt_cache(
        prompt_input_ids=list(range(512)),
        image_spans=[],
        prompt_cache=prompt_cache,
        rope_deltas=rope_deltas,
    )
    restored = coordinator.restore(
        prompt_input_ids=list(range(512)) + [999],
        image_spans=[],
    )

    assert restored is not None
    assert restored.cached_prefix_len == 512
    assert restored.prompt_cache is prompt_cache
    assert restored.rope_deltas is rope_deltas
    assert cache_store.recorded_tokens == [(512, 0)]


def test_coordinator_trims_hot_branch_and_drops_rope():
    """A branch from hot cache trims reusable KV and recomputes rope state."""
    cache_store = _FakeCacheStore()
    coordinator, _ = _coordinator(cache_store)
    prompt_cache = [_kv_cache(768), _kv_cache(768)]

    coordinator.store_hot_prompt_cache(
        prompt_input_ids=list(range(768)),
        image_spans=[],
        prompt_cache=prompt_cache,
        rope_deltas=object(),
    )
    restored = coordinator.restore(
        prompt_input_ids=list(range(512)) + [-1],
        image_spans=[],
    )
    kv_keys = [cache.state[0] for cache in prompt_cache]
    mx.eval(kv_keys)

    assert restored is not None
    assert restored.cached_prefix_len == 512
    assert restored.prompt_cache is prompt_cache
    assert restored.rope_deltas is None
    assert [keys.shape[2] for keys in kv_keys] == [512, 512]
    assert cache_store.recorded_tokens == [(512, 0)]


def test_coordinator_trims_hidden_reasoning_for_trimmable_image_followup():
    """Trimmable hot caches can restore the prompt boundary after hidden reasoning."""
    cache_store = _FakeCacheStore()
    coordinator, _ = _coordinator(cache_store)
    base_prompt = list(range(300))
    reasoning_tokens = [1001, 1002]
    response_tokens = [2001, 2002]
    followup_tokens = [3001, 3002]
    image_spans = [PromptImageSpan(start=40, end=90, image_hash="image")]
    completed_tokens = base_prompt + reasoning_tokens + response_tokens
    followup_prompt = base_prompt + response_tokens + followup_tokens
    prompt_cache = [_kv_cache(len(completed_tokens))]

    coordinator.store_hot_prompt_cache(
        prompt_input_ids=completed_tokens,
        image_spans=image_spans,
        prompt_cache=prompt_cache,
        rope_deltas=object(),
    )
    restored = coordinator.restore(
        prompt_input_ids=followup_prompt,
        image_spans=image_spans,
    )
    kv_keys, _ = prompt_cache[0].state
    mx.eval(kv_keys)

    assert restored is not None
    assert restored.cached_prefix_len == len(base_prompt)
    assert restored.prompt_cache is prompt_cache
    assert restored.rope_deltas is None
    assert kv_keys.shape[2] == len(base_prompt)
    assert cache_store.recorded_tokens == [
        (len(base_prompt), len(followup_prompt) - 1 - len(base_prompt))
    ]


def test_coordinator_uses_disk_when_hidden_reasoning_hot_cache_cannot_trim():
    """Gemma4-style rotating caches may force fallback to a chunked disk restore."""
    cache_store = _FakeCacheStore(disk_prefix_len=768)
    coordinator, _ = _coordinator(cache_store)
    base_prompt = list(range(1200))
    reasoning_tokens = [2001, 2002]
    response_tokens = [3001, 3002]
    followup_tokens = [4001, 4002]
    image_spans = [PromptImageSpan(start=500, end=760, image_hash="image")]
    completed_tokens = base_prompt + reasoning_tokens + response_tokens
    followup_prompt = base_prompt + response_tokens + followup_tokens
    prompt_cache = [_rotating_kv_cache(len(completed_tokens), max_size=1024)]

    coordinator.store_hot_prompt_cache(
        prompt_input_ids=completed_tokens,
        image_spans=image_spans,
        prompt_cache=prompt_cache,
        rope_deltas=object(),
    )
    restored = coordinator.restore(
        prompt_input_ids=followup_prompt,
        image_spans=image_spans,
    )

    assert restored is not None
    assert restored.cached_prefix_len == 768
    assert restored.prompt_cache == ["disk-cache"]
    assert restored.rope_deltas is None
    assert cache_store.loaded_plans == [cache_store.restore_plan]
    assert cache_store.recorded_tokens == [(768, len(followup_prompt) - 1 - 768)]


def test_coordinator_prefers_longer_disk_restore():
    """Disk wins when it can restore more tokens than the hot cache."""
    cache_store = _FakeCacheStore(disk_prefix_len=512)
    coordinator, _ = _coordinator(cache_store)

    coordinator.store_hot_prompt_cache(
        prompt_input_ids=list(range(256)),
        image_spans=[],
        prompt_cache=["hot-cache"],
        rope_deltas=object(),
    )
    restored = coordinator.restore(
        prompt_input_ids=list(range(700)),
        image_spans=[],
    )

    assert restored is not None
    assert restored.cached_prefix_len == 512
    assert restored.prompt_cache == ["disk-cache"]
    assert restored.rope_deltas is None
    assert cache_store.loaded_plans == [cache_store.restore_plan]
    assert cache_store.recorded_tokens == [(512, 187)]


def _recurrent_cache(marker: float) -> ArraysCache:
    cache = ArraysCache(size=2)
    cache[0] = mx.full((1, 3), marker)
    cache[1] = mx.full((1, 2, 2), marker)
    return cache


def _hybrid_followup(*, disk_prefix_len=None, base_len=300, with_end_state=True):
    """A hybrid model's cache (attention + recurrent layers) after prompt -> reasoning -> answer,
    and the follow-up of a client that sends back the answer without the reasoning."""
    cache_store = _FakeCacheStore(disk_prefix_len=disk_prefix_len)
    coordinator, _ = _coordinator(cache_store)
    base_prompt = list(range(base_len))
    completed_tokens = base_prompt + [1001, 1002] + [2001, 2002]
    followup_prompt = base_prompt + [2001, 2002] + [3001, 3002]
    recurrent = _recurrent_cache(1.0)   # the state when the prompt had been read
    end_state = capture_prompt_end_state([_kv_cache(base_len), recurrent], base_len) if with_end_state else None
    recurrent[0] = mx.full((1, 3), 9.0)  # generation moves the state on: new arrays in the slots
    recurrent[1] = mx.full((1, 2, 2), 9.0)
    prompt_cache = [_kv_cache(len(completed_tokens)), recurrent]
    coordinator.store_hot_prompt_cache(
        prompt_input_ids=completed_tokens,
        image_spans=[],
        prompt_cache=prompt_cache,
        rope_deltas=object(),
        prompt_end_state=end_state,
    )
    restored = coordinator.restore(prompt_input_ids=followup_prompt, image_spans=[])
    return restored, prompt_cache, base_prompt, cache_store


def test_coordinator_goes_back_to_the_prompt_end_when_a_recurrent_layer_cannot_trim():
    restored, prompt_cache, base_prompt, _ = _hybrid_followup(disk_prefix_len=256)

    assert restored is not None
    assert restored.source == "hot"
    assert restored.cached_prefix_len == len(base_prompt)
    assert restored.trimmed_tokens == 4
    assert restored.rope_deltas is None
    assert restored.prompt_cache is prompt_cache
    assert prompt_cache[1][0].tolist() == [[9.0, 9.0, 9.0]]   # nothing moved on the cache thread
    assert restored.finish() is True                           # the generation thread does it
    kv_keys, _ = prompt_cache[0].state
    assert kv_keys.shape[2] == len(base_prompt)
    assert prompt_cache[1][0].tolist() == [[1.0, 1.0, 1.0]]
    assert prompt_cache[1][1].tolist() == [[[1.0, 1.0], [1.0, 1.0]]]


def test_coordinator_without_a_prompt_end_state_still_falls_back_to_disk():
    restored, _, _, cache_store = _hybrid_followup(disk_prefix_len=256, with_end_state=False)

    assert restored is not None
    assert restored.source == "disk"
    assert restored.cached_prefix_len == 256
    assert cache_store.loaded_plans == [cache_store.restore_plan]


def test_coordinator_prefers_a_disk_checkpoint_past_the_prompt_end():
    """The disk plan is only ever a prefix both prompts share; when it reaches further than the
    end of the held prompt it serves more."""
    restored, _, _, _ = _hybrid_followup(disk_prefix_len=302)

    assert restored is not None
    assert restored.source == "disk"
    assert restored.cached_prefix_len == 302


def test_prompt_end_state_is_not_taken_when_every_layer_trims_or_one_is_not_ours():
    assert capture_prompt_end_state([_kv_cache(8)], 8) is None
    assert capture_prompt_end_state([_kv_cache(2000), _rotating_kv_cache(2000, max_size=1024)], 2000) is None


def test_coordinator_does_not_go_back_when_the_prompts_part_ways_inside_the_held_prompt():
    cache_store = _FakeCacheStore(disk_prefix_len=256)
    coordinator, _ = _coordinator(cache_store)
    base_prompt = list(range(300))
    recurrent = _recurrent_cache(1.0)
    coordinator.store_hot_prompt_cache(
        prompt_input_ids=base_prompt + [2001],
        image_spans=[],
        prompt_cache=[_kv_cache(301), recurrent],
        rope_deltas=None,
        prompt_end_state=capture_prompt_end_state([_kv_cache(300), recurrent], 300),
    )
    restored = coordinator.restore(prompt_input_ids=base_prompt[:280] + [7, 8, 9], image_spans=[])

    assert restored is not None
    assert restored.source == "disk"

