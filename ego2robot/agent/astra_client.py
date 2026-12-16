"""Responses transport and auditable, crash-resumable local accounting."""
from contextlib import contextmanager
from http.client import HTTPException
import csv
import random
import threading
import base64
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import transport
else:
    import transport

MODEL = 'gpt-6.3-astra'
ATTEMPTS = 10
MAX_CONCURRENCY = int(os.getenv('MAX_CONCURRENCY', '6'))
if MAX_CONCURRENCY < 1:
    raise ValueError('MAX_CONCURRENCY must be positive')
_SLOTS = threading.Semaphore(MAX_CONCURRENCY)
_COOLDOWN_LOCK = threading.Lock()
_CSV_LOCK = threading.Lock()
_resume_at = 0.


@contextmanager
def gateway_slot():
    # Recheck after acquiring a slot, including when another worker extended the pause.
    with _SLOTS:
        while True:
            with _COOLDOWN_LOCK:
                remaining = _resume_at - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(remaining)
        yield


def cool_down():
    global _resume_at
    with _COOLDOWN_LOCK:
        _resume_at = max(_resume_at, time.monotonic() + random.uniform(10, 15))



SYSTEM = Path(__file__).with_name('system_prompt.txt').read_text()
LEDGER = ROOT / 'ledger'
CACHE = ROOT / 'api_cache'
FIELDS = ('call_id episode_id stage embodiment model requested_effort response_model '
          'response_effort start end elapsed_s http_status parsed uncached_input_tokens '
          'cached_input_tokens output_tokens total_tokens est_cost_usd error_type').split()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.' + uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False,
                              default=lambda v: v.tolist()) + '\n')
    os.replace(tmp, path)


def records():
    rows = [json.loads(f.read_text()) for f in (LEDGER / 'raw_calls').glob('*.json')]
    return sorted(rows, key=lambda row: row['start'])


def rebuild_ledger_csv():
    with _CSV_LOCK:
        return _write_csv()


def _write_csv():
    LEDGER.mkdir(exist_ok=True)
    tmp = LEDGER / (uuid4().hex + '.tmp')
    rows = records()
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(LEDGER / 'live_costs.csv')
    return rows


def digest(b):
    return hashlib.sha256(b).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


class ContractError(ValueError):
    """Only a locally defined validation label may be exposed to the retry."""
    def __init__(self, label):
        super().__init__(label)
        self.label = label


def parse(response):
    raw = ''.join(part['text'] for item in response.get('output', [])
                  for part in item.get('content', []) if part.get('type') == 'output_text')
    raw = raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```')
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError('JSON object expected')
    json.dumps(obj, allow_nan=False)
    return obj


def ask(request, *, episode_id, stage, embodiment='', images=(), tag='', effort='max',
        max_output_tokens=None, timeout=1200, validate=None, call_ids=None):
    if effort not in ('medium', 'high', 'max'):
        raise ValueError('invalid effort')
    prompt = json.dumps(request, default=lambda v: v.tolist(), sort_keys=True,
                        separators=(',', ':'), allow_nan=False)
    blobs = [Path(p).read_bytes() for p in images]
    key = [MODEL, effort, digest(SYSTEM.encode()), digest(prompt.encode()),
           [digest(b) for b in blobs], tag]
    cache = CACHE / (digest(json.dumps(key).encode()) + '.json')
    # A separate image-prefetch worker may be writing this exact request.
    # The default is immediate dispatch. Only a fully committed file is read.
    if stage=='perception':
        deadline = time.monotonic()+float(os.getenv('EGO_PREFETCH_WAIT_S','0'))
        while not cache.exists() and time.monotonic()<deadline:
            time.sleep(1)
    if cache.exists():
        saved = json.loads(cache.read_text())
        provenance = json.loads((LEDGER/'raw_calls'/(saved['call_id']+'.json')).read_text())
        if (provenance['response_model']==MODEL and provenance['response_effort']==effort
                and provenance['total_tokens'] is not None and provenance['parsed']):
            if validate:
                validate(saved['result'])
            if call_ids is not None:
                call_ids.append(saved['call_id'])
            return saved['result']
        # Preserve the original provider output even when it cannot establish effort.
        dump(CACHE/(saved['call_id']+'.json'),saved)
    contents = [dict(type='input_image', image_url='data:image/jpeg;base64,' +
                     base64.b64encode(b).decode('ascii')) for b in blobs]
    contents.append(dict(type='input_text', text=prompt))
    body = dict(model=MODEL, reasoning=dict(effort=effort), stream=True, store=False,
                input=[dict(role='developer', content=SYSTEM), dict(role='user', content=contents)])
    if stage=='perception':
        from .response_format import PERCEPTION
        body['text'] = dict(format=PERCEPTION)
    if max_output_tokens is not None:
        body["max_output_tokens"] = max_output_tokens
    invalid_outputs = 0
    for attempt in range(ATTEMPTS):
        cid = uuid4().hex
        if call_ids is not None:
            call_ids.append(cid)
        path = LEDGER / 'raw_calls' / (cid + '.json')
        row = dict.fromkeys(FIELDS)
        retry = True
        with gateway_slot():
            row.update(call_id=cid, episode_id=episode_id, embodiment=embodiment, stage=stage,
                       requested_effort=effort, model=MODEL, start=now(), parsed=False,
                       error_type='interrupted')
            dump(path, row)
            start = time.monotonic()
            try:
                status, resp = transport.call('/v1/responses', body, timeout=timeout)
                if status in (429, 503):
                    cool_down()
            except (OSError, HTTPException, json.JSONDecodeError, UnicodeError, KeyError) as exc:
                status, resp = None, {}
                row['error_type'] = type(exc).__name__
            except Exception as exc:
                status, resp, retry = None, {}, False
                row['error_type'] = type(exc).__name__
        try:
            row.update(http_status=status, response_model=resp.get('model'),
                       response_effort=(resp.get('reasoning') or {}).get('effort'))
            usage = resp.get('usage')
            if usage and 'input_tokens' in usage:
                cached = (usage.get('input_tokens_details') or {}).get('cached_tokens', 0)
                fresh = usage['input_tokens'] - cached
                out = usage['output_tokens']
                row.update(uncached_input_tokens=fresh, cached_input_tokens=cached,
                           output_tokens=out, total_tokens=usage.get('total_tokens', fresh+cached+out),
                           est_cost_usd=round((8*fresh + .4*cached + 40*out)/1e6, 9))
            if status is None:
                pass
            elif status != 200:
                retry = status in (408, 409, 425, 429) or 500 <= status < 600
                row['error_type'] = 'http_error'
                if status in (400,422) and 'text' in body:
                    # Gateways without structured decoding still go through
                    # the same evidence and enum checks before caching.
                    del body['text']
                    retry = True
            elif resp.get('status') == 'incomplete':
                reason = (resp.get('incomplete_details') or {}).get('reason')
                known = ('max_output_tokens','content_filter','timeout','server_error',
                         'stream_timeout','max_tokens','length','cancelled','interrupted')
                row['error_type'] = 'incomplete_'+(reason if reason in known else 'other')
                retry = reason!='content_filter'
                if 'max_output_tokens' in body:
                    body['max_output_tokens'] *= 2
            elif resp.get('status') == 'failed' or resp.get('error'):
                row['error_type'] = 'response_failed'
            elif (row['response_model'] and row['response_model'] != MODEL and
                  not row['response_model'].startswith(MODEL+'-')):
                retry = False
                row['error_type'] = 'model_mismatch'
            elif row['response_effort'] and row['response_effort'] != effort:
                retry = False
                row['error_type'] = 'effort_mismatch'
            elif (row['response_effort'] is None or row['response_model'] is None or
                  row['total_tokens'] is None):
                row['error_type'] = 'missing_provenance'
            else:
                result = parse(resp)
                if validate:
                    validate(result)
                row.update(parsed=True, error_type=None)
        except Exception as exc:
            # Never persist exception messages, request data, headers or raw wire responses.
            row['error_type'] = type(exc).__name__
            if isinstance(exc, ContractError):
                row['error_type'] += '_' + exc.label.replace(' ', '_')
                contents.append(dict(type='input_text', text='Recheck this contract field before '
                                     'returning the full JSON object: '+exc.label))
            invalid_outputs += 1
            retry = invalid_outputs < 3
        finally:
            row.update(end=now(), elapsed_s=round(time.monotonic()-start, 4))
            dump(path, row)
        print(stage, episode_id, cid, row['http_status'], row['error_type'] or 'ok',
              row['elapsed_s'], 's, cached', row['cached_input_tokens'], flush=True)
        if row['parsed']:
            dump(cache, dict(call_id=cid, result=result))
            return result
        if not retry or attempt == ATTEMPTS - 1:
            raise RuntimeError(f"{stage} failed: {row['error_type']} status {row['http_status']}")
        time.sleep(min(90, 3 * 2**attempt) + random.uniform(0.5, 3.0))
