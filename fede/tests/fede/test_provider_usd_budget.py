import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal

import pytest

from fede.providers.base import GenerationRequest, GenerationResponse, ProviderError
from fede.providers.cache import CachedProvider
from fede.providers.factory import BudgetedProvider, provider_from_config


class Backend:
    def __init__(self, response=None, error=False):
        self.response = response or GenerationResponse("ok", usage={"input_tokens": 5, "output_tokens": 5})
        self.calls = 0
        self.error = error

    def generate(self, request):
        self.calls += 1
        if self.error:
            raise ProviderError("HTTP timeout after dispatch")
        return self.response

    def close(self):
        pass


PRICING = {"input_per_million": 1, "output_per_million": 2}
REQUEST = GenerationRequest(messages=({"role": "user", "content": "hello"},), max_output_tokens=100)


def test_usd_budget_requires_pricing_before_any_provider_call():
    with pytest.raises(ProviderError, match="requires generation.pricing"):
        provider_from_config({"generation": {"provider": "fake"}, "budget": {"max_llm_usd": 1}})
    for amount in (-1, float("nan"), float("inf")):
        with pytest.raises(ProviderError, match="finite nonnegative"):
            BudgetedProvider(Backend(), max_usd=amount, pricing=PRICING)


def test_usd_reservation_rejects_before_charge_and_settles_actual_usage(tmp_path):
    backend = Backend()
    limited = BudgetedProvider(backend, max_usd=.001, pricing=PRICING)
    with pytest.raises(ProviderError, match="before request reservation"):
        limited.generate(REQUEST)
    assert backend.calls == 0
    ledger = tmp_path / "calls.jsonl"
    provider = BudgetedProvider(backend, max_usd=.1, pricing=PRICING, ledger=ledger)
    assert provider.generate(REQUEST).text == "ok"
    assert provider.committed_usd == Decimal("0.000015")
    resumed = BudgetedProvider(backend, max_usd=.1, pricing=PRICING, ledger=ledger)
    assert resumed.calls == 1 and resumed.committed_usd == provider.committed_usd
    assert resumed.input_tokens == 5 and resumed.output_tokens == 5


def test_http_failure_retains_reserve_across_resume(tmp_path):
    ledger = tmp_path / "calls.jsonl"
    provider = BudgetedProvider(Backend(error=True), max_usd=.006, pricing=PRICING, ledger=ledger)
    with pytest.raises(ProviderError, match="HTTP timeout"):
        provider.generate(REQUEST)
    assert provider.committed_usd > 0
    backend = Backend()
    resumed = BudgetedProvider(backend, max_usd=.006, pricing=PRICING, ledger=ledger)
    assert resumed.committed_usd == provider.committed_usd
    with pytest.raises(ProviderError, match="USD budget exhausted"):
        resumed.generate(REQUEST)
    assert backend.calls == 0


def test_cache_hit_does_not_reserve_again_and_missing_usage_stays_reserved(tmp_path):
    backend = Backend(GenerationResponse("ok", usage={}))
    budget = BudgetedProvider(backend, max_usd=.006, pricing=PRICING, ledger=tmp_path / "calls.jsonl")
    cached = CachedProvider(budget, mapping={})
    cached.generate(REQUEST)
    reserved = budget.committed_usd
    assert cached.generate(REQUEST).cache_hit
    assert backend.calls == 1 and budget.committed_usd == reserved and reserved > 0


def test_multimodal_dollar_limit_requires_explicit_context_bound():
    request = GenerationRequest(messages=({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]},))
    budget = BudgetedProvider(Backend(), max_usd=1, pricing=PRICING)
    with pytest.raises(ProviderError, match="input_token_upper_bound"):
        budget.generate(request)
    budget = BudgetedProvider(Backend(), max_usd=1, pricing={**PRICING, "input_token_upper_bound": 200000})
    assert budget.generate(request).text == "ok"


def test_historical_unpriced_ledger_cannot_silently_reset_usd_budget(tmp_path):
    ledger = tmp_path / "calls.jsonl"
    BudgetedProvider(Backend(), ledger=ledger).generate(REQUEST)
    with pytest.raises(ProviderError, match="historical ledger"):
        BudgetedProvider(Backend(), ledger=ledger, max_usd=1, pricing=PRICING)


def test_two_provider_instances_share_persistent_reservation(tmp_path):
    ledger = tmp_path / "calls.jsonl"
    first = BudgetedProvider(Backend(error=True), max_usd=.006, pricing=PRICING, ledger=ledger)
    second = BudgetedProvider(Backend(), max_usd=.006, pricing=PRICING, ledger=ledger)
    with pytest.raises(ProviderError, match="HTTP timeout"):
        first.generate(REQUEST)
    with pytest.raises(ProviderError, match="USD budget exhausted"):
        second.generate(REQUEST)
    assert second.provider.calls == 0


def _reservations(path):
    return [r for r in map(json.loads, path.read_text().splitlines()) if r['event'] == 'reserved']


def test_explicit_ledger_path_is_shared_across_provider_outputs(tmp_path):
    ledger = tmp_path / 'shared.jsonl'
    config = {'generation': {'provider': 'fake'},
              'budget': {'max_llm_calls': 2, 'ledger_path': str(ledger)}}
    first = provider_from_config(config, output=tmp_path / 'stage-one')
    second = provider_from_config(config, output=tmp_path / 'stage-two')
    first.generate(REQUEST)
    second.generate(replace(REQUEST, sample_idx=1))
    assert first.generate(REQUEST).cache_hit
    with pytest.raises(ProviderError, match='call budget exhausted'):
        first.generate(replace(REQUEST, sample_idx=2))
    assert len(_reservations(ledger)) == 2
    assert not (tmp_path / 'stage-one/provider_calls.jsonl').exists()


def test_two_stages_proposer_and_vision_share_sealed_delivery_budget(tmp_path, monkeypatch):
    from run_delivery_validation import delivery_budget_scope

    config = {'generation': {'provider': 'fake', 'vision': {'max_calls': 1}},
              'budget': {'max_llm_calls': 3}}
    scope = delivery_budget_scope(config, tmp_path)
    path = tmp_path / 'scope.json'
    path.write_text(json.dumps(scope))
    monkeypatch.setenv('FEDE_BUDGET_SCOPE_FILE', str(path))
    monkeypatch.setenv('FEDE_BUDGET_SCOPE_SHA256', scope['sha256'])
    native = provider_from_config(config, output=tmp_path / 'stage-one')
    proposer = provider_from_config(config, output=tmp_path / 'stage-two/proposer')
    vision = provider_from_config({'generation': {'provider': 'fake'},
        'budget': {'scope': 'vision', 'max_llm_calls': 99}}, output=tmp_path / 'stage-two/vision')
    native.generate(REQUEST)
    proposer.generate(REQUEST)
    vision.generate(REQUEST)
    assert native.generate(REQUEST).cache_hit
    assert proposer.generate(REQUEST).cache_hit
    assert vision.generate(REQUEST).cache_hit
    with pytest.raises(ProviderError, match='delivery_total'):
        native.generate(replace(REQUEST, sample_idx=1))
    with pytest.raises(ProviderError, match='call budget exhausted'):
        vision.generate(replace(REQUEST, sample_idx=1))
    global_rows = _reservations(tmp_path / 'budget/global_calls.jsonl')
    assert len(global_rows) == 3 and all(not r['usd_budget_enabled'] for r in global_rows)
    assert len(_reservations(tmp_path / 'budget/vision_calls.jsonl')) == 1
    # A new stage/process sees the same exhausted total, not a fresh 3 calls.
    resumed = provider_from_config(config, output=tmp_path / 'stage-three')
    with pytest.raises(ProviderError, match='delivery_total'):
        resumed.generate(REQUEST)
    assert not (tmp_path / 'stage-three/provider_calls.jsonl').exists()
    changed = {**scope, 'global_max_llm_calls': 100}
    path.write_text(json.dumps(changed))
    with pytest.raises(ProviderError, match='scope integrity'):
        provider_from_config(config, output=tmp_path / 'stage-four')


def test_vision_limit_does_not_consume_global_reservation(tmp_path):
    ledger = tmp_path / 'global.jsonl'
    config = {'generation': {'provider': 'fake'}, 'budget': {'scope': 'vision', 'max_llm_calls': 1,
        'global_ledger_path': str(ledger), 'global_max_llm_calls': 4}}
    vision = provider_from_config(config, output=tmp_path / 'vision')
    vision.generate(REQUEST)
    with pytest.raises(ProviderError, match='vision'):
        vision.generate(replace(REQUEST, sample_idx=1))
    assert len(_reservations(ledger)) == 1


def test_global_timeout_retains_reserve_and_concurrent_instances_cannot_overspend(tmp_path):
    ledger = tmp_path / 'global.jsonl'
    providers = [BudgetedProvider(Backend(error=i == 0), ledger=tmp_path / f'local-{i}.jsonl',
        global_budget=BudgetedProvider(None, ledger=ledger, max_calls=2, scope='delivery_total'))
        for i in range(8)]
    def call(provider):
        try:
            provider.generate(REQUEST)
        except ProviderError:
            return False
        return True
    # The failed HTTP request keeps both reservations.
    assert call(providers[0]) is False
    with ThreadPoolExecutor(max_workers=7) as pool:
        assert sum(pool.map(call, providers[1:])) == 1
    assert sum(provider.provider.calls for provider in providers) == 2
    assert len(_reservations(ledger)) == 2
    assert len(list(tmp_path.glob('local-*.jsonl'))) == 2


def test_constructor_waits_for_inflight_ledger_append(tmp_path):
    import fcntl

    ledger = tmp_path / 'calls.jsonl'
    started = threading.Event()
    def restore():
        started.set()
        return BudgetedProvider(Backend(), ledger=ledger, max_calls=2)
    with ThreadPoolExecutor(max_workers=1) as pool, ledger.with_suffix('.jsonl.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            ledger.write_text('{"event":"reserved","call_id":1')
            future = pool.submit(restore)
            assert started.wait(timeout=5)
            assert not future.done()
            with ledger.open('a') as stream:
                stream.write(',"reserved_usd":"0","usd_budget_enabled":false}\n')
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
        assert future.result(timeout=5).calls == 1
