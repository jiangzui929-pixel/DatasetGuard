from pathlib import Path
import io
import json
import zipfile

import pytest

from guard import *


P = Path(__file__).parents[1] / 'samples'


def demo():
    return [read_jsonl((P / f'{split}.jsonl').read_text(encoding='utf-8'))
            for split in ('train', 'test')]


def test_candidates():
    a,b=demo(); m={key(x):x for x in detect(a,b)}
    assert m['tr1','te1']['reason']=='normalized exact'
    assert ('tr2','te2') in m
    assert m['tr3','te3']['risk']
    assert not any(x[1]=='te4' for x in m)
def test_undo_and_export():
    a,b=demo(); m=detect(a,b); r=Review(); r.set(('tr3','te3'),'duplicate'); assert r.undo(); r.set(('tr3','te3'),'keep'); r.set(('tr1','te1'),'duplicate'); r.set(('tr2','te2'),'duplicate')
    z=zipfile.ZipFile(io.BytesIO(export(a,b,m,r)))
    assert [x['id'] for x in read_jsonl(z.read('test_clean.jsonl').decode())]==['te3','te4']
    assert read_jsonl(z.read('train_clean.jsonl').decode())==a
    assert len(b)==4
@pytest.mark.parametrize('bad',['','bad','{}','[]','{"id":"a","text":"b","source":"c"}\n{"id":"a","text":"b","source":"c"}'])
def test_invalid(bad):
    with pytest.raises(ValueError): read_jsonl(bad)
def test_metrics():
    assert metrics({1,2},{1,3},{1,2,3,4})==dict(tp=1,fp=1,fn=1,tn=1,precision=.5,recall=.5,accuracy=.5)
def test_undo_previous():
    r=Review(); k=('a','b'); r.set(k,'keep'); r.set(k,'duplicate'); r.undo(); assert r.decisions[k]=='keep'; r.undo(); assert not r.decisions; assert not r.undo()


def test_review_persistence_keeps_audit_history_and_undo(tmp_path):
    path = tmp_path / 'reviews.json'
    review = Review()
    review.set(('train-1', 'test-1'), 'keep')
    review.set(('train-1', 'test-1'), 'duplicate')

    save_review(path, 'dataset-signature', review)
    loaded = load_review(path, 'dataset-signature')
    assert loaded.decisions == {('train-1', 'test-1'): 'duplicate'}
    assert [event['action'] for event in loaded.events] == ['set', 'set']
    assert loaded.events[-1]['timestamp']
    assert loaded.undo()
    assert loaded.decisions == {('train-1', 'test-1'): 'keep'}
    save_review(path, 'dataset-signature', loaded)
    reloaded = load_review(path, 'dataset-signature')
    assert reloaded.decisions == loaded.decisions
    assert [event['action'] for event in reloaded.events] == ['set', 'set', 'undo']
    assert reloaded.undo()
    assert reloaded.decisions == {}


def test_review_store_is_scoped_to_signature_and_excludes_text(tmp_path):
    path = tmp_path / 'private_data' / 'reviews.json'
    review = Review()
    review.set(('train-1', 'test-1'), 'duplicate')
    save_review(path, 'one', review)

    assert load_review(path, 'two').decisions == {}
    saved = path.read_text(encoding='utf-8')
    assert 'train-1' in saved
    assert 'sample text' not in saved


@pytest.mark.parametrize('bad_pair', [(), ('train',), ('train', ''), (1, 'test')])
def test_review_rejects_invalid_pair_ids(bad_pair):
    with pytest.raises(ValueError, match='pair'):
        Review().set(bad_pair, 'duplicate')


@pytest.mark.parametrize('bad', [
    '{"id":1,"text":"text","source":"source"}',
    '{"id":"id","text":" ","source":"source"}',
    '{"id":"id","text":"text","source":""}',
    '{"id":"id","text":"text","source":"source"}\nnot-json',
])
def test_jsonl_validation_rejects_invalid_fields_and_reports_line(bad):
    with pytest.raises(ValueError):
        read_jsonl(bad)


def test_detection_threshold_validation_and_empty_inputs():
    a, b = demo()
    for threshold in (-0.01, 1.01, float('nan'), None, '0.5', True):
        with pytest.raises(ValueError, match='threshold'):
            detect(a, b, threshold)
    assert detect([], b) == []


def test_corrupt_review_store_fails_explicitly(tmp_path):
    path = tmp_path / 'reviews.json'
    path.write_text('{not-json', encoding='utf-8')
    with pytest.raises(ValueError, match='review store'):
        load_review(path, 'signature')


def test_inconsistent_persisted_history_is_rejected():
    with pytest.raises(ValueError, match='history'):
        Review.from_dict({
            'decisions': [{'train_id': 'a', 'test_id': 'b', 'decision': 'duplicate'}],
            'history': [],
            'events': [],
        })
