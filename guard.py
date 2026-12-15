"""Cross-split leakage candidate detection and non-destructive review."""
import io
import json
import os
import re
import tempfile
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def read_jsonl(text):
    rows=[]; ids=set()
    for n,line in enumerate(text.splitlines(),1):
        if not line.strip(): continue
        try: row=json.loads(line)
        except ValueError as e: raise ValueError(f'Line {n}: invalid JSON') from e
        if not isinstance(row,dict) or not all(isinstance(row.get(k),str) and row[k].strip() for k in ('id','text','source')):
            raise ValueError(f'Line {n}: id, text, source must be nonempty strings')
        if row['id'] in ids: raise ValueError(f'Line {n}: duplicate id')
        ids.add(row['id']); rows.append(row)
    if not rows: raise ValueError('Dataset is empty')
    return rows

def risk(a,b):
    pattern=r'不超过|不少于|不得|不能|不是|超过|少于|至少|至多|不|未|\b(?:not|never|without|at most|at least|more than|less than|must|must not)\b|\d+(?:\.\d+)?|[<>≤≥]'
    return Counter(re.findall(pattern,normalize(a))) != Counter(re.findall(pattern,normalize(b)))

def detect(train,test,threshold=.35):
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not 0 <= threshold <= 1):
        raise ValueError('Invalid threshold')
    if not train or not test: return []
    a=[normalize(x['text']) for x in train]; b=[normalize(x['text']) for x in test]
    matrix=TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True).fit_transform(a+b)
    matches=[]
    for start in range(0,len(test),128):
        scores=cosine_similarity(matrix[len(a)+start:len(a)+start+128],matrix[:len(a)])
        for j,row in enumerate(scores,start):
            for i,score in enumerate(row):
                exact=a[i]==b[j] or a[i].replace(' ','')==b[j].replace(' ','')
                if not exact and score<threshold: continue
                warning=not exact and risk(a[i],b[j]); matches.append(dict(train_id=train[i]['id'],test_id=test[j]['id'],train_text=train[i]['text'],test_text=test[j]['text'],train_source=train[i]['source'],test_source=test[j]['source'],score=round(float(score),4),reason='normalized exact' if exact else ('critical token changed' if warning else 'character TF-IDF similarity'),risk=warning))
    return sorted(matches,key=lambda x:(x['test_id'],-x['score'],x['train_id']))

def key(m): return (m['train_id'],m['test_id'])
class Review:
    def __init__(self):
        self.decisions = {}
        self.history = []
        self.events = []

    @staticmethod
    def _pair(pair):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or
                not all(isinstance(item, str) and item for item in pair)):
            raise ValueError('Review pair must contain two nonempty string IDs')
        return tuple(pair)

    @staticmethod
    def _decision(decision, allow_none=False):
        if allow_none and decision is None:
            return
        if decision not in ('duplicate', 'keep'):
            raise ValueError('Invalid decision')

    def set(self,k,decision):
        k = self._pair(k)
        self._decision(decision)
        previous = self.decisions.get(k)
        self.history.append((k, previous, decision))
        self.decisions[k] = decision
        self.events.append({
            'action': 'set', 'pair': k, 'previous': previous,
            'decision': decision, 'timestamp': _timestamp(),
        })

    def undo(self):
        if not self.history:
            return False
        k,old,_=self.history.pop()
        previous = self.decisions[k]
        if old is None: self.decisions.pop(k,None)
        else: self.decisions[k]=old
        self.events.append({
            'action': 'undo', 'pair': k, 'previous': previous,
            'decision': old, 'timestamp': _timestamp(),
        })
        return True

    def to_dict(self):
        def entry(pair, previous, decision):
            return {
                'train_id': pair[0], 'test_id': pair[1],
                'previous': previous, 'decision': decision,
            }

        return {
            'decisions': [
                {'train_id': pair[0], 'test_id': pair[1], 'decision': decision}
                for pair, decision in sorted(self.decisions.items())
            ],
            'history': [
                entry(pair, previous, decision)
                for pair, previous, decision in self.history
            ],
            'events': [
                {
                    'action': event['action'], 'train_id': event['pair'][0],
                    'test_id': event['pair'][1], 'previous': event['previous'],
                    'decision': event['decision'], 'timestamp': event['timestamp'],
                }
                for event in self.events
            ],
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError('Invalid saved review data')
        decisions = data.get('decisions', [])
        history = data.get('history', [])
        events = data.get('events', [])
        if not all(isinstance(items, list) for items in (decisions, history, events)):
            raise ValueError('Invalid saved review data')
        review = cls()
        for item in decisions:
            if not isinstance(item, dict):
                raise ValueError('Invalid saved review decision')
            pair = cls._pair((item.get('train_id'), item.get('test_id')))
            cls._decision(item.get('decision'))
            if pair in review.decisions:
                raise ValueError('Duplicate saved review decision')
            review.decisions[pair] = item['decision']
        for item in history:
            if not isinstance(item, dict):
                raise ValueError('Invalid saved review history')
            pair = cls._pair((item.get('train_id'), item.get('test_id')))
            previous, decision = item.get('previous'), item.get('decision')
            cls._decision(previous, allow_none=True)
            cls._decision(decision)
            review.history.append((pair, previous, decision))
        history_state = {}
        for pair, previous, decision in review.history:
            if history_state.get(pair) != previous:
                raise ValueError('Inconsistent saved review history')
            history_state[pair] = decision
        if history_state != review.decisions:
            raise ValueError('Saved review history does not match decisions')

        event_state = {}
        event_history = []
        for item in events:
            if not isinstance(item, dict) or item.get('action') not in ('set', 'undo'):
                raise ValueError('Invalid saved review event')
            pair = cls._pair((item.get('train_id'), item.get('test_id')))
            previous, decision = item.get('previous'), item.get('decision')
            cls._decision(previous, allow_none=True)
            cls._decision(decision, allow_none=item['action'] == 'undo')
            if event_state.get(pair) != previous:
                raise ValueError('Inconsistent saved review event history')
            if item['action'] == 'set':
                event_history.append((pair, previous, decision))
                event_state[pair] = decision
            else:
                if not event_history or event_history[-1][0] != pair:
                    raise ValueError('Inconsistent saved review undo event')
                _, restored, _ = event_history.pop()
                if restored != decision:
                    raise ValueError('Inconsistent saved review undo event')
                if decision is None:
                    event_state.pop(pair, None)
                else:
                    event_state[pair] = decision
            timestamp = item.get('timestamp')
            if not isinstance(timestamp, str) or not timestamp:
                raise ValueError('Invalid saved review event timestamp')
            review.events.append({
                'action': item['action'], 'pair': pair, 'previous': previous,
                'decision': decision, 'timestamp': timestamp,
            })
        if event_history != review.history or event_state != review.decisions:
            raise ValueError('Saved review events do not match decisions')
        return review


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def load_review(path, signature):
    """Load persisted audit state for one exact dataset-and-threshold signature."""
    path = Path(path)
    if not path.exists():
        return Review()
    try:
        with path.open(encoding='utf-8') as file:
            store = json.load(file)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f'Cannot read review store: {error}') from error
    if not isinstance(store, dict) or store.get('version') != 1 or not isinstance(store.get('reviews'), dict):
        raise ValueError('Invalid review store format')
    saved = store['reviews'].get(signature)
    return Review() if saved is None else Review.from_dict(saved)


def save_review(path, signature, review):
    """Atomically save review decisions and audit history without storing dataset text."""
    path = Path(path)
    store = {'version': 1, 'reviews': {}}
    if path.exists():
        try:
            with path.open(encoding='utf-8') as file:
                store = json.load(file)
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f'Cannot update review store: {error}') from error
        if not isinstance(store, dict) or store.get('version') != 1 or not isinstance(store.get('reviews'), dict):
            raise ValueError('Invalid review store format')
    store['reviews'][signature] = review.to_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=path.parent,
                prefix=path.name + '.', suffix='.tmp', delete=False) as file:
            temporary_path = Path(file.name)
            json.dump(store, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        raise ValueError(f'Cannot save review store: {error}') from error
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

def metrics(predicted,truth,universe):
    p,t,u=map(set,(predicted,truth,universe))
    if not p<=u or not t<=u: raise ValueError('Pairs outside labeled universe')
    tp=len(p&t); fp=len(p-t); fn=len(t-p); tn=len(u-(p|t))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,accuracy=(tp+tn)/len(u) if u else None)

def jsonl(rows): return ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
def export(train,test,matches,review):
    removed={t for (a,t),d in review.decisions.items() if d=='duplicate'}
    changes=[dict(m,decision=review.decisions.get(key(m),'pending'),test_removed=m['test_id'] in removed) for m in matches]
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('train_clean.jsonl',jsonl(train)); z.writestr('test_clean.jsonl',jsonl(r for r in test if r['id'] not in removed)); z.writestr('changes.jsonl',jsonl(changes)); z.writestr('summary.json',json.dumps({'train_count':len(train),'test_count':len(test),'removed_test_ids':sorted(removed),'pending_pairs':sum(c['decision']=='pending' for c in changes),'policy':'Remove test sample if any pair is confirmed duplicate; never modify input files.'},ensure_ascii=False,indent=2))
    return buf.getvalue()
