import datetime
import hashlib
import json
import pathlib
import subprocess
import uuid

CODE = pathlib.Path(__file__).resolve().parents[1]
ROOT = CODE.parent

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(value).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def save(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def version():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(CODE), *args]).decode().strip()
    try:
        status = git('status', '--porcelain')
        # Include untracked Python/config source too; HEAD alone never identifies dirty code.
        files = sorted(set(git('ls-files').splitlines()) | set(git('ls-files','--others','--exclude-standard').splitlines()))
        changes = {p:file_hash(CODE/p) for p in files if (CODE/p).is_file()}
        return {'commit':git('rev-parse','HEAD'), 'branch':git('branch','--show-current'), 'dirty':bool(status), 'status':status, 'source_tree_sha256':digest(changes)}
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise RuntimeError('Actual Git version is required for this checkout') from e

class Records:
    def __init__(self, path, identity):
        self.path = pathlib.Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        self.identity = identity

    def add(self, kind, **record):
        record = {**self.identity, **record}
        record.setdefault('record_id',uuid.uuid4().hex)
        record.setdefault('timestamp', now())
        with open(self.path/(kind+'.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False)+'\n')
            f.flush()
        return record

def parse_json(text):
    # Parse one JSON object, including conventional fenced replies, without exec/eval.
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == '{':
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
    raise ValueError('model response contains no JSON object')

def new_id():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:10]

def invalidated_episodes(run_dir):
    invalid=set()
    for path in (pathlib.Path(run_dir)/'invalidations').glob('*.json'):
        invalid.update(json.loads(path.read_text(encoding='utf-8')).get('episode_ids',[]))
    return invalid
