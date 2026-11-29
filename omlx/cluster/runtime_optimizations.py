# SPDX-License-Identifier: Apache-2.0
"""Capability-gated optimizations for the pinned MLX-LM pipeline worker."""

from __future__ import annotations

import importlib
import inspect
import math
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .performance import ExecutionSettings


def _capability(
    *,
    enabled: bool,
    active: bool,
    reason: str,
) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "active": bool(active),
        "reason": reason,
    }


def _supports_coordinator_sampling(
    pipeline_model: Any,
    *,
    batchable: bool,
    world_size: int,
) -> tuple[bool, str]:
    if world_size < 2:
        return False, "requires more than one pipeline rank"
    if not batchable:
        return False, "model is not compatible with MLX-LM continuous batching"
    call = type(pipeline_model).__dict__.get("__call__")
    if not callable(call):
        return False, "pipeline model has no callable forward path"
    try:
        source = inspect.getsource(call)
    except (OSError, TypeError):
        return False, "pipeline forward source is unavailable for validation"
    required = (
        "pipeline_rank",
        "pipeline_size",
        "distributed.all_gather",
        "distributed.send",
    )
    if any(token not in source for token in required):
        return False, "pipeline forward does not match the validated output contract"
    if source.count("distributed.all_gather") != 1:
        return False, "pipeline forward has an ambiguous collective output path"
    if source.count("distributed.send") != 1:
        return False, "pipeline forward has an ambiguous send path"
    return True, "validated final hidden-state gather replaced by token all-sum"


def _supports_native_async_step(generation_batch: Any) -> bool:
    step = getattr(generation_batch, "_step", None)
    try:
        source = inspect.getsource(step)
    except (OSError, TypeError):
        return False
    return "async_eval" in source and "_next_tokens" in source


def _supports_rank_zero_logits(model: Any) -> tuple[bool, int, str]:
    """Validate that worker ranks may advance the model without an LM head."""

    if not getattr(model, "_omlx_supports_rank_zero_logits", False):
        return False, 0, "model adapter has no rank-zero logits contract"
    call = type(model).__dict__.get("__call__")
    if not callable(call):
        return False, 0, "model adapter has no direct callable forward path"
    try:
        signature = inspect.signature(call)
    except (TypeError, ValueError):
        return False, 0, "model adapter forward signature is unavailable"
    if "skip_logits" not in signature.parameters:
        return False, 0, "model adapter does not explicitly accept skip_logits"
    try:
        vocab_size = int(model._omlx_output_vocab_size)
    except (AttributeError, TypeError, ValueError):
        return False, 0, "model adapter does not declare its output vocabulary"
    if vocab_size < 1:
        return False, 0, "model adapter declared an invalid output vocabulary"
    return (
        True,
        vocab_size,
        "worker ranks skip the vocabulary projection and log-softmax",
    )


def _agree_across_ranks(group: Any, local: dict[str, bool]) -> dict[str, bool]:
    """Keep a capability only if every rank supports it.

    Each rank validates the optimized paths against its own pipeline stage and
    runtime, but those paths change which collectives a rank issues. Ranks that
    resolve them differently wait on different collectives and deadlock without
    an error (#3521), so every rank votes and the minimum wins.
    """

    import mlx.core as mx

    names = sorted(local)
    votes = mx.array([1 if local[name] else 0 for name in names], dtype=mx.int32)
    totals = mx.distributed.all_sum(votes, group=group)
    mx.eval(totals)
    world_size = int(group.size())
    return {
        name: int(total) == world_size for name, total in zip(names, totals.tolist())
    }


def _supports_pipeline_prompt(prompt_batch: Any) -> tuple[bool, str]:
    """Validate the exact MLX-LM prompt loop this module replaces.

    This deliberately checks behavior-bearing source tokens instead of merely
    checking that a method with the right name exists. A future MLX-LM release
    can change cache preparation/finalization or prompt ownership without
    silently running a stale monkeypatch.
    """

    prompt = getattr(prompt_batch, "prompt", None)
    base_prompt = getattr(prompt_batch, "_omlx_base_prompt", prompt)
    known_wrapper = getattr(prompt_batch, "_omlx_prompt_wrapper", prompt)
    if prompt not in {base_prompt, known_wrapper}:
        return False, "another prompt-processing patch owns this model's prefill"
    try:
        source = inspect.getsource(base_prompt)
    except (OSError, TypeError):
        return False, "pinned prompt-processing source is unavailable"
    required = (
        "_right_pad_prompts",
        "self.prefill_step_size",
        "self.model(",
        "c.prepare(",
        "c.finalize()",
        "mx.eval([c.state for c in self.prompt_cache])",
    )
    if any(token not in source for token in required):
        return False, "MLX-LM prompt loop does not match the validated contract"
    return (
        True,
        "validated staggered chunk scheduler, bounded async send window, and "
        "cross-prompt single-stream prefill overlap",
    )


DEFAULT_PREFILL_SEND_WINDOW = 2


class _PrefillSendWindow:
    """Bounded FIFO window of asynchronous inter-stage prefill sends.

    Keeping ``(send_op, payload)`` pairs alive until their transport completes
    prevents premature buffer reuse while JACCL/ring RDMA reads the activation,
    bounds in-flight boundary memory to ``max_inflight`` chunks, and lets the
    upstream stage roll straight from chunk ``k`` into chunk ``k + 1`` (and
    into the next prompt's chunk ``0``) without waiting for the downstream
    stage to finish computing chunk ``k``.
    """

    def __init__(
        self,
        mx_mod: Any,
        *,
        max_inflight: int = DEFAULT_PREFILL_SEND_WINDOW,
    ) -> None:
        self._mx = mx_mod
        self.max_inflight = max(1, int(max_inflight))
        self._inflight: deque[tuple[Any, Any]] = deque()

    def __len__(self) -> int:
        return len(self._inflight)

    def post(self, send_op: Any, payload: Any) -> None:
        self._mx.async_eval(send_op)
        self._inflight.append((send_op, payload))
        while len(self._inflight) > self.max_inflight:
            oldest_op, _ = self._inflight.popleft()
            self._mx.eval(oldest_op)

    def drain(self) -> None:
        while self._inflight:
            oldest_op, _ = self._inflight.popleft()
            self._mx.eval(oldest_op)

    def clear(self) -> None:
        self._inflight.clear()


def _supports_overlapped_batch_prefill(batch_generator_cls: Any) -> bool:
    if batch_generator_cls is None:
        return False
    required = ("_next", "_make_batch", "remove", "extract_cache", "close")
    return all(callable(getattr(batch_generator_cls, name, None)) for name in required)


@dataclass(frozen=True)
class PrefillSlot:
    """One rank's work in a fill/drain pipeline timeline."""

    iteration: int
    start: int | None
    end: int | None

    @property
    def is_real(self) -> bool:
        return self.start is not None


def pipeline_prefill_schedule(
    token_count: int,
    prefill_step_size: int,
    *,
    rank: int,
    world_size: int,
) -> tuple[PrefillSlot, ...]:
    """Return the Exo-style staggered fill/steady/drain schedule for one rank.

    Dummy slots do not issue a collective. Pipeline ``recv``/``send`` calls
    provide the actual dependency between adjacent ranks; issuing a different
    collective in a dummy slot would reorder the distributed graph and can
    deadlock. The slots remain explicit so telemetry and tests can prove every
    rank has the same total timeline and the expected offset.
    """

    if token_count < 0:
        raise ValueError("token_count must be non-negative")
    if prefill_step_size < 1:
        raise ValueError("prefill_step_size must be positive")
    if world_size < 2:
        raise ValueError("pipeline prefill requires at least two ranks")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be inside the pipeline world")

    chunks = int(math.ceil(token_count / prefill_step_size))
    slots: list[PrefillSlot] = []
    total = chunks + world_size - 1
    # MLX-LM's pipeline flows from the highest rank to rank zero: rank r
    # receives from r+1 and sends to r-1. Exo's native pipeline numbers the
    # source stage as rank zero, so its ``rank`` leading-dummy formula must be
    # mirrored here. Using it verbatim makes rank zero block in recv while the
    # highest rank is still in a dummy slot.
    leading = world_size - 1 - rank
    for iteration in range(total):
        chunk = iteration - leading
        if 0 <= chunk < chunks:
            start = chunk * prefill_step_size
            slots.append(
                PrefillSlot(
                    iteration=iteration,
                    start=start,
                    end=min(start + prefill_step_size, token_count),
                )
            )
        else:
            slots.append(PrefillSlot(iteration=iteration, start=None, end=None))
    return tuple(slots)


@contextmanager
def wait_for_pipeline_peers_on_host(model: Any) -> Iterator[None]:
    """Wait for pipeline peers on the CPU during prefill and the steps after it.

    A GPU op that reads a ring/JACCL transfer waits inside its Metal command
    buffer, and Metal fails the buffer after ~5 s including that wait. A peer's
    long prefill chunk outlasts it.
    """

    import mlx.core as mx

    pipeline_model = getattr(model, "model", None)
    if getattr(pipeline_model, "pipeline_size", 1) < 2:
        yield
        return

    call = type(pipeline_model).__call__
    state = threading.local()
    transfers = {
        name: getattr(mx.distributed, name)
        for name in ("send", "recv", "recv_like", "all_gather")
    }

    def host_waited(name: str, transfer: Any) -> Any:
        def wait(*args: Any, **kwargs: Any) -> Any:
            value = transfer(*args, **kwargs)
            mode = getattr(state, "mode", None)
            # Prefill never evaluates the final gather.
            if mode == "decode" or (mode == "prefill" and name != "all_gather"):
                mx.eval(value)
            return value

        return wait

    def tracked_call(instance: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
        steps = getattr(state, "steps", 0)
        if getattr(inputs, "ndim", 0) > 1 and inputs.shape[1] > 1:
            # Two decode steps, plus a one-token prompt remainder that looks
            # like decode.
            state.mode, state.steps = "prefill", 3
        elif steps:
            state.mode, state.steps = "decode", steps - 1
            mx.eval(inputs)
        try:
            return call(instance, inputs, *args, **kwargs)
        finally:
            state.mode = None

    for name, transfer in transfers.items():
        setattr(mx.distributed, name, host_waited(name, transfer))
    type(pipeline_model).__call__ = tracked_call
    try:
        yield
    finally:
        type(pipeline_model).__call__ = call
        for name, transfer in transfers.items():
            setattr(mx.distributed, name, transfer)


@contextmanager
def install_runtime_optimizations(
    model: Any,
    group: Any,
    execution: ExecutionSettings,
    *,
    batchable: bool,
    pipeline_parallel: bool = True,
) -> Iterator[dict[str, dict[str, Any]]]:
    """Install opt-in token-only output while reporting every capability."""

    import mlx.core as mx

    mlx_generate = importlib.import_module("mlx_lm.generate")

    pipeline_model = getattr(model, "model", None)
    world_size = int(group.size())
    sampling_supported, sampling_reason = _supports_coordinator_sampling(
        pipeline_model,
        batchable=batchable,
        world_size=world_size,
    )
    if not pipeline_parallel:
        sampling_supported = False
        sampling_reason = "pure tensor parallelism keeps MLX-LM's synchronized sampler"
    generation_batch_cls = getattr(mlx_generate, "GenerationBatch", None)
    prompt_batch_cls = getattr(mlx_generate, "PromptProcessingBatch", None)
    native_async = (
        _supports_native_async_step(generation_batch_cls)
        if generation_batch_cls
        else False
    )
    prompt_supported, prompt_reason = (
        _supports_pipeline_prompt(prompt_batch_cls)
        if prompt_batch_cls
        else (False, "MLX-LM has no prompt-processing batch")
    )
    (
        rank_zero_logits_supported,
        output_vocab_size,
        rank_zero_logits_reason,
    ) = _supports_rank_zero_logits(model)
    if execution.sampling_rank_only and pipeline_parallel and world_size > 1:
        agreed = _agree_across_ranks(
            group,
            {
                "prompt": prompt_supported,
                "rank_zero_logits": rank_zero_logits_supported,
                "sampling": sampling_supported,
            },
        )
        if sampling_supported and not agreed["sampling"]:
            sampling_supported = False
            sampling_reason = (
                "another rank cannot use the validated rank-zero sampling path"
            )
        if rank_zero_logits_supported and not agreed["rank_zero_logits"]:
            rank_zero_logits_supported = False
            rank_zero_logits_reason = (
                "another rank's model adapter has no rank-zero logits contract"
            )
        if prompt_supported and not agreed["prompt"]:
            prompt_supported = False
            prompt_reason = "another rank cannot use the validated pipeline prompt loop"
    sampling_active = execution.sampling_rank_only and sampling_supported
    rank_zero_logits_active = sampling_active and rank_zero_logits_supported
    prefill_active = (
        execution.async_overlap
        and sampling_active
        and prompt_supported
        and pipeline_parallel
        and execution.prefill_step_size > 1
    )
    batching_enabled = execution.pipeline_microbatch_size > 1
    batching_active = batching_enabled and batchable
    capabilities = {
        "coalesced_batching": _capability(
            enabled=batching_enabled,
            active=batching_active,
            reason=(
                "MLX-LM continuous batching coalesces up to "
                f"{execution.pipeline_microbatch_size} requests per target batch"
                if batchable
                else (
                    "this model's KV cache cannot be merged, so MLX-LM serves "
                    "requests sequentially"
                )
            ),
        ),
        "sampling_rank_only": _capability(
            enabled=execution.sampling_rank_only,
            active=sampling_active,
            reason=(
                sampling_reason
                if execution.sampling_rank_only
                else "experimental optimization is disabled"
            ),
        ),
        "rank_zero_logits": _capability(
            enabled=execution.sampling_rank_only,
            active=rank_zero_logits_active,
            reason=rank_zero_logits_reason,
        ),
        "async_overlap": _capability(
            enabled=execution.async_overlap,
            active=execution.async_overlap and native_async,
            reason=(
                "pinned MLX-LM GenerationBatch dispatches the next token with "
                "mx.async_eval"
                if native_async
                else "pinned generation step has no validated async dispatch"
            ),
        ),
        "cache_affinity": _capability(
            enabled=execution.cache_affinity,
            active=execution.cache_affinity,
            reason=(
                "all requests for this model stay on one persistent deployment "
                "and its rank-local prompt caches"
                if execution.cache_affinity
                else "deployment cache affinity is disabled"
            ),
        ),
        "pipeline_prefill_overlap": _capability(
            enabled=execution.async_overlap and execution.sampling_rank_only,
            active=prefill_active,
            reason=(
                prompt_reason
                if prefill_active
                else (
                    prompt_reason
                    if sampling_active
                    else (
                        "requires the validated rank-zero sampling path; this model "
                        "keeps MLX-LM's synchronized prefill"
                    )
                )
            ),
        ),
    }
    if not sampling_active:
        yield capabilities
        return

    original_all_gather = mx.distributed.all_gather
    original_send = mx.distributed.send
    original_pipeline_call = type(pipeline_model).__call__
    original_generation_step = mlx_generate.GenerationBatch._step
    original_prompt = (
        mlx_generate.PromptProcessingBatch.prompt if prefill_active else None
    )
    batch_generator_cls = getattr(mlx_generate, "BatchGenerator", None)
    cross_prompt_overlap_active = prefill_active and _supports_overlapped_batch_prefill(
        batch_generator_cls
    )
    original_bg_next = (
        batch_generator_cls._next if cross_prompt_overlap_active else None
    )
    original_bg_remove = (
        batch_generator_cls.remove if cross_prompt_overlap_active else None
    )
    original_bg_extract = (
        batch_generator_cls.extract_cache if cross_prompt_overlap_active else None
    )
    original_bg_close = (
        batch_generator_cls.close if cross_prompt_overlap_active else None
    )
    local_state = threading.local()
    send_window = _PrefillSendWindow(mx, max_inflight=DEFAULT_PREFILL_SEND_WINDOW)

    def selective_all_gather(value: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(local_state, "skip_final_gather", False):
            return value
        return original_all_gather(value, *args, **kwargs)

    def local_pipeline_output(
        instance: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        previous = getattr(local_state, "skip_final_gather", False)
        local_state.skip_final_gather = True
        try:
            return original_pipeline_call(instance, *args, **kwargs)
        finally:
            local_state.skip_final_gather = previous

    def queued_pipeline_send(value: Any, *args: Any, **kwargs: Any) -> Any:
        """Materialize a stage output and defer only the transport operation."""

        if not getattr(local_state, "queue_prefill_sends", False):
            return original_send(value, *args, **kwargs)
        # Breaking the graph here is essential. Without it, the send remains
        # entangled with the entire layer graph and the downstream recv cannot
        # make forward progress while this rank starts its next chunk.
        mx.eval(value)
        pending = getattr(local_state, "pending_prefill_sends", None)
        if pending is None:
            pending = []
            local_state.pending_prefill_sends = pending
        pending.append((value, args, kwargs))
        return value

    def flush_prefill_sends() -> None:
        pending = getattr(local_state, "pending_prefill_sends", [])
        local_state.pending_prefill_sends = []
        for value, args, kwargs in pending:
            sent = original_send(value, *args, **kwargs)
            send_window.post(sent, value)

    def staggered_pipeline_prompt(instance: Any, tokens: list[list[int]]) -> None:
        """Pinned PromptProcessingBatch.prompt with pipeline fill/drain."""

        if len(instance.uids) != len(tokens):
            raise ValueError("The batch length doesn't match the number of inputs")
        if not tokens:
            return
        before_prompt = getattr(instance, "_omlx_before_prompt", None)
        if callable(before_prompt):
            before_prompt()

        for stored, incoming in zip(instance.tokens, tokens):
            stored += incoming

        lengths = [len(prompt) for prompt in tokens]
        max_length = max(lengths)
        padding = [max_length - length for length in lengths]
        max_padding = max(padding)
        if max_padding > 0:
            tokens_array = mlx_generate._right_pad_prompts(
                tokens,
                max_length=max_length,
            )
            for cache in instance.prompt_cache:
                cache.prepare(lengths=lengths, right_padding=padding)
        else:
            tokens_array = mx.array(tokens)

        # ``prefill_step_size`` is already the memory-admitted chunk size used
        # by MLX-LM and the rank prefill guard. Dividing it by the world size
        # here made a two-rank 4096-token deployment execute 2048-token chunks,
        # doubling every cache-state barrier and send boundary on long prompts.
        #
        # Staggering still overlaps adjacent stages: it is the rank offset in
        # ``pipeline_prefill_schedule`` that creates fill/steady/drain, not a
        # private reduction of the guarded compute chunk.
        step = max(1, int(instance.prefill_step_size))
        schedule = pipeline_prefill_schedule(
            int(tokens_array.shape[1]),
            step,
            rank=int(group.rank()),
            world_size=world_size,
        )
        local_state.pending_prefill_sends = []
        try:
            for slot in schedule:
                if not slot.is_real:
                    continue
                local_state.queue_prefill_sends = True
                try:
                    if rank_zero_logits_active:
                        instance.model(
                            tokens_array[:, slot.start : slot.end],
                            cache=instance.prompt_cache,
                            skip_logits=True,
                        )
                    else:
                        instance.model(
                            tokens_array[:, slot.start : slot.end],
                            cache=instance.prompt_cache,
                        )
                finally:
                    local_state.queue_prefill_sends = False
                flush_prefill_sends()
                mx.eval([cache.state for cache in instance.prompt_cache])
                mx.clear_cache()
        except Exception:
            send_window.clear()
            raise
        finally:
            local_state.queue_prefill_sends = False
            # A cancelled/failed prefill must never leak an old activation into
            # the next request.
            local_state.pending_prefill_sends = []
        if max_padding > 0:
            for cache in instance.prompt_cache:
                cache.finalize()
            mx.eval([cache.state for cache in instance.prompt_cache])
            mx.clear_cache()

    def _is_prompt_ready_for_decode(proc: list[Any]) -> bool:
        segments = proc[0]
        return len(segments) == 1 and len(segments[0]) == 1

    def overlapped_batch_next(instance: Any, *args: Any, **kwargs: Any) -> Any:
        """Prefill concurrent prompts one B=1 stream at a time, back-to-back.

        Stock MLX-LM merges concurrent prompts into one ``B > 1`` prompt batch,
        which forces right-padding on mismatched lengths, doubles activation
        memory, and disables ``B == 1`` fused prefill kernels (such as GLM-5.3
        fused KDA/HC prefill). Prefilling each admitted prompt at ``B == 1``
        while keeping ``send_window`` open across the prompt boundary lets the
        upstream stage roll straight from prompt ``i``'s final chunk into
        prompt ``i + 1``'s first chunk with no inter-prompt drain/fill bubble,
        then merges the completed caches once all admitted prompts reach their
        final decode token.
        """

        singles: list[tuple[Any, list[Any]]] = getattr(instance, "_omlx_singles", None)
        if singles is None:
            singles = []
            instance._omlx_singles = singles

        if (
            not singles
            and len(instance._generation_batch) == 0
            and len(instance._prompt_batch) == 0
            and instance.prefill_batch_size > 1
            and len(instance._unprocessed_sequences) >= 2
        ):
            admit = min(
                instance.prefill_batch_size,
                instance.completion_batch_size,
                len(instance._unprocessed_sequences),
            )
            if admit >= 2:
                for _ in range(admit):
                    batch = instance._make_batch(1)
                    proc = instance._currently_processing.pop()
                    singles.append((batch, proc))

        if singles:
            target_idx = next(
                (
                    idx
                    for idx, (_, proc) in enumerate(singles)
                    if not _is_prompt_ready_for_decode(proc)
                ),
                None,
            )
            if target_idx is not None:
                batch, proc = singles[target_idx]
                align = getattr(instance, "_omlx_align_prefill_step", None)
                if callable(align):
                    align([(batch.uids[0], proc[0])])
                response = mlx_generate.PromptProcessingBatch.Response(
                    batch.uids[0], 0, False, False
                )
                segments = proc[0]
                step = max(1, int(instance.prefill_step_size))
                batch.prefill_step_size = step
                take = min(len(segments[0]), step)
                chunk = segments[0][:take]
                segments[0] = segments[0][take:]
                if len(segments[0]) == 0:
                    segments.pop(0)
                    response.end_of_segment = True
                proc[1] += len(chunk)
                response.progress = (proc[1], proc[2])
                instance._counters.prompt_tokens += len(chunk)
                tic = time.perf_counter()
                batch.prompt([chunk])
                instance._counters.prompt_time += time.perf_counter() - tic
                return [response], []

            # Every admitted single-stream prompt has reached its final token.
            # Drain in-flight prefill sends before merging caches and issuing
            # the first decode collective.
            send_window.drain()
            for batch, proc in singles:
                instance._prompt_batch.extend(batch)
                instance._currently_processing.append(proc)
            singles.clear()

        return original_bg_next(instance, *args, **kwargs)

    def overlapped_batch_extract_cache(instance: Any, uids: Any) -> dict[Any, Any]:
        singles: list[tuple[Any, list[Any]]] = getattr(instance, "_omlx_singles", ())
        if not singles:
            return original_bg_extract(instance, uids)
        uid_set = set(uids)
        results: dict[Any, Any] = {}
        remaining: list[Any] = []
        by_uid = {batch.uids[0]: batch for batch, _ in singles}
        for uid in uids:
            batch = by_uid.get(uid)
            if batch is not None and uid in uid_set:
                results[uid] = (batch.extract_cache(0), batch.tokens[0])
            else:
                remaining.append(uid)
        if remaining:
            results.update(original_bg_extract(instance, remaining))
        return results

    def overlapped_batch_remove(
        instance: Any, uids: Any, return_prompt_caches: bool = False
    ) -> dict[Any, Any]:
        singles: list[tuple[Any, list[Any]]] = getattr(instance, "_omlx_singles", None)
        if not singles:
            send_window.drain()
            return original_bg_remove(
                instance, uids, return_prompt_caches=return_prompt_caches
            )
        uid_list = list(uids)
        uid_set = set(uid_list)
        single_uids = {batch.uids[0] for batch, _ in singles}
        hit = uid_set & single_uids
        if not hit:
            return original_bg_remove(
                instance, uid_list, return_prompt_caches=return_prompt_caches
            )
        send_window.drain()
        caches: dict[Any, Any] = {}
        if return_prompt_caches:
            caches = overlapped_batch_extract_cache(instance, uid_list)
        instance._omlx_singles = [
            (batch, proc) for batch, proc in singles if batch.uids[0] not in hit
        ]
        remaining = [uid for uid in uid_list if uid not in hit]
        if remaining:
            other = original_bg_remove(instance, remaining, return_prompt_caches=False)
            if return_prompt_caches and other:
                caches.update(other)
        return caches

    def overlapped_batch_close(instance: Any) -> Any:
        send_window.drain()
        singles = getattr(instance, "_omlx_singles", None)
        if singles is not None:
            singles.clear()
        return original_bg_close(instance)

    def coordinator_generation_step(instance: Any) -> Any:
        """Pinned GenerationBatch._step with one token collective per batch."""

        send_window.drain()
        instance._current_tokens = instance._next_tokens
        instance._current_logprobs = instance._next_logprobs
        inputs = instance._current_tokens
        coordinator = int(group.rank()) == 0
        if coordinator or not rank_zero_logits_active:
            logits = instance.model(inputs[:, None], cache=instance.prompt_cache)
            logits = logits[:, -1, :]
        else:
            instance.model(
                inputs[:, None],
                cache=instance.prompt_cache,
                skip_logits=True,
            )
            # The token all-sum must be issued after this rank's stage send.
            # MiniMax anchors that lazy send in its last KV cache entry, so
            # materializing the cache state both advances the cache and fixes
            # the distributed operation order without paying for an LM head.
            cache_states = [cache.state for cache in instance.prompt_cache]
            if not cache_states:
                raise RuntimeError(
                    "rank-zero logits requires a cache state to anchor the "
                    "worker-stage send"
                )
            mx.eval(cache_states)
            logits = None

        token_context = []
        if any(instance.logits_processors):
            token_context = [
                token_buffer.update_and_fetch(inputs[index : index + 1])
                for index, token_buffer in enumerate(instance._token_context)
            ]
            if logits is not None:
                processed_logits = []
                for index in range(len(instance.uids)):
                    sample_logits = logits[index : index + 1]
                    for processor in instance.logits_processors[index]:
                        sample_logits = processor(
                            token_context[index],
                            sample_logits,
                        )
                    processed_logits.append(sample_logits)
                logits = mx.concatenate(processed_logits, axis=0)

        if logits is not None:
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        else:
            # Worker ResponseGenerator instances still index this vector while
            # draining their private response queues. Its values never leave
            # the worker, but it must retain the real vocabulary width.
            placeholder = mx.zeros((output_vocab_size,), dtype=mx.float32)
            logprobs = mx.stack([placeholder] * len(instance.uids))

        if coordinator:
            if any(instance.samplers):
                all_samples = []
                for index in range(len(instance.uids)):
                    sampler = instance.samplers[index] or instance.fallback_sampler
                    all_samples.append(sampler(logprobs[index : index + 1]))
                sampled = mx.concatenate(all_samples, axis=0)
            else:
                sampled = instance.fallback_sampler(logprobs)
        else:
            sampled = mx.zeros((len(instance.uids),), dtype=mx.uint32)

        # Rank zero contributes the selected IDs; all other ranks contribute
        # zeros. Every rank therefore advances the same local KV state without
        # gathering a hidden-state tensor.
        sampled = mx.distributed.all_sum(sampled, group=group)
        instance._next_tokens = sampled
        instance._next_logprobs = list(logprobs)
        # Schedule the logprob graph (and with it this rank's lazy stage
        # transfer) before the token all-sum. With the all-sum first, a CUDA
        # rank deadlocks: the CPU stream finishes the collective but its
        # event-signal kernel launch blocks while the GPU spins waiting for
        # that signal (#4743).
        mx.async_eval(
            instance._next_logprobs,
            token_context,
            instance._next_tokens,
        )

        mx.eval(inputs, instance._current_logprobs)
        input_values = inputs.tolist()
        for sequence_tokens, token in zip(instance.tokens, input_values):
            sequence_tokens.append(token)
        return input_values, instance._current_logprobs

    mx.distributed.all_gather = selective_all_gather
    mx.distributed.send = queued_pipeline_send
    type(pipeline_model).__call__ = local_pipeline_output
    mlx_generate.GenerationBatch._step = coordinator_generation_step
    if prefill_active:
        mlx_generate.PromptProcessingBatch.prompt = staggered_pipeline_prompt
    if cross_prompt_overlap_active:
        batch_generator_cls._next = overlapped_batch_next
        batch_generator_cls.extract_cache = overlapped_batch_extract_cache
        batch_generator_cls.remove = overlapped_batch_remove
        batch_generator_cls.close = overlapped_batch_close
    try:
        yield capabilities
    finally:
        send_window.drain()
        if cross_prompt_overlap_active:
            batch_generator_cls._next = original_bg_next
            batch_generator_cls.extract_cache = original_bg_extract
            batch_generator_cls.remove = original_bg_remove
            batch_generator_cls.close = original_bg_close
        if original_prompt is not None:
            mlx_generate.PromptProcessingBatch.prompt = original_prompt
        mlx_generate.GenerationBatch._step = original_generation_step
        type(pipeline_model).__call__ = original_pipeline_call
        mx.distributed.send = original_send
        mx.distributed.all_gather = original_all_gather
