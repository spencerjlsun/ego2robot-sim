"""One live design review. Reuse its response on subsequent invocations."""
import json
from pathlib import Path
if __package__:
    from .astra_client import CACHE, MODEL, ask, dump, rebuild_ledger_csv
else:
    from astra_client import CACHE, MODEL, ask, dump, rebuild_ledger_csv

NOTES = CACHE / 'reviews' / 'astra_design_notes.json'
TOPICS = ['occlusion', 'scale', 'partition', 'parallel_jaw', 'allegro_16dof',
          'mobile_bimanual', 'repair']


def check(notes):
    for key in TOPICS:
        for field in ('bottleneck', 'schema_change', 'perception_instruction', 'repair_instruction'):
            if not isinstance(notes[key][field], str) or not notes[key][field]:
                raise ValueError('missing design recommendation')


def reviewed_design():
    """Reuse a verified review even after incorporating it into the system prefix."""
    if NOTES.is_file():
        notes = json.loads(NOTES.read_text())
        check(notes)
        reviews = {r['call_id'] for r in rebuild_ledger_csv()
                   if r['stage']=='consultation' and r['parsed'] and r['http_status']==200
                   and r['response_model']==MODEL and r['response_effort']=='max'}
        for path in CACHE.glob('*.json'):
            saved = json.loads(path.read_text())
            if saved['call_id'] in reviews and saved['result']==notes:
                return saved['call_id']
    return consult()


def consult():
    request = dict(stage='consultation', topics=TOPICS,
        objective='Critique v6 Real-to-Sim bottleneck hypotheses given only the supplied brief, '
        'without claiming access to v6 code. Design concrete prompt and workflow improvements '
        'for 5 monocular keyframes -> selective world JSON -> adapter -> MuJoCo -> up to two '
        'bounded diagnostic JSON patches. Handle hidden contacts, metric anchoring, photographic '
        'plate masks, non-1:1 rewrites for all three hand/base regimes and failure attribution. '
        'Pilot includes sponge transfer, two-pin insertion, cup reorientation, and stationary '
        'and mobile tray transport. Include uncertainty and avoid verifier gaming.',
        contract='Top-level key per listed topic. Each value is an object with four short strings: '
        'bottleneck, schema_change, perception_instruction, repair_instruction. The last two are '
        'direct instructions for a model and will be inserted verbatim in the respective prompts. '
        'Use <=45 words per string. Also provide top-level workflow (ordered array of strings) '
        'and example_patch (object).')
    ids = []
    try:
        notes = ask(request, episode_id='design', stage='consultation', effort='max',
                    tag='v7-design', validate=check, max_output_tokens=12000, call_ids=ids)
        dump(NOTES, notes)
        return ids[-1]
    finally:
        rebuild_ledger_csv()


if __name__ == '__main__':
    print('Reviewed design', reviewed_design())
