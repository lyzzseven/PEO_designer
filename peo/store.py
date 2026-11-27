import json
import sqlite3
import time
from pathlib import Path
from .data import validate,digest

class Store:
    def __init__(self,path,c):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True);self.c=c
        with self.connect() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS samples(dataset TEXT,id TEXT,body TEXT,PRIMARY KEY(dataset,id));
            CREATE TABLE IF NOT EXISTS proposals(id TEXT PRIMARY KEY,dataset TEXT,body TEXT,status TEXT,created REAL);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,kind TEXT,body TEXT,created REAL);
            CREATE TABLE IF NOT EXISTS versions(id TEXT PRIMARY KEY,dataset TEXT,path TEXT,score REAL,promoted INTEGER,meta TEXT,created REAL);''')
    def connect(self):return sqlite3.connect(self.path,timeout=30)
    def log(self,kind,body):
        with self.connect() as db:db.execute('INSERT INTO events(kind,body,created) VALUES(?,?,?)',(kind,json.dumps(body,ensure_ascii=False),time.time()))
    def add(self,dataset,rows):
        validate(rows,self.c)
        existing=self.rows(dataset);validate(existing+rows,self.c)
        kinds={r['data_kind']=='synthetic' for r in existing+rows}
        if len(kinds)>1:raise ValueError('禁止在同一数据集中混合模拟与真实数据')
        with self.connect() as db:
            db.executemany('INSERT INTO samples VALUES(?,?,?)',[(dataset,r['sample_id'],json.dumps(r,ensure_ascii=False)) for r in rows])
        self.log('import',{'dataset':dataset,'count':len(rows),'hash':digest(rows)})
    def rows(self,dataset):
        with self.connect() as db:return [json.loads(r[0]) for r in db.execute('SELECT body FROM samples WHERE dataset=? ORDER BY id',(dataset,))]
    def propose(self,dataset,result):
        with self.connect() as db:
            for candidate in result['candidates']:
                row=candidate['process']
                db.execute('INSERT OR IGNORE INTO proposals VALUES(?,?,?,?,?)',(row['sample_id'],dataset,json.dumps(candidate,ensure_ascii=False),'pending',time.time()))
        self.log('recommend',{'dataset':dataset,'count':len(result['candidates']),'mode':result['mode']})
    def pending(self,dataset):
        with self.connect() as db:return [json.loads(r[0]) for r in db.execute("SELECT body FROM proposals WHERE dataset=? AND status='pending'",(dataset,))]
    def feedback(self,dataset,sid,outputs,study_group,protocol):
        if not outputs or not study_group or not protocol:raise ValueError('须填写实测指标、实验批次和测试协议')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            found=db.execute('SELECT body,status FROM proposals WHERE id=? AND dataset=?',(sid,dataset)).fetchone()
            if not found or found[1]!='pending':raise ValueError('实验编号不存在或已经回流')
            row=json.loads(found[0])['process'];row.update(outputs=outputs,study_group=study_group,protocol=protocol)
            kinds={r['data_kind'] for r in self.rows(dataset)}
            row['data_kind']='synthetic' if kinds=={'synthetic'} else 'experimental'
            validate([row],self.c)
            db.execute('INSERT INTO samples VALUES(?,?,?)',(dataset,sid,json.dumps(row,ensure_ascii=False)))
            db.execute("UPDATE proposals SET status='completed' WHERE id=?",(sid,))
            db.execute('INSERT INTO events(kind,body,created) VALUES(?,?,?)',('feedback',json.dumps({'sample_id':sid,'outputs':outputs,'protocol':protocol},ensure_ascii=False),time.time()))
        return row
    def versions(self,dataset):
        with self.connect() as db:
            return [{'id':r[0],'score':r[1],'promoted':bool(r[2]),'meta':json.loads(r[3]),'created':r[4]} for r in db.execute('SELECT id,score,promoted,meta,created FROM versions WHERE dataset=? ORDER BY created DESC',(dataset,))]
    def latest(self,dataset):
        with self.connect() as db:
            r=db.execute('SELECT path FROM versions WHERE dataset=? AND promoted=1 ORDER BY created DESC LIMIT 1',(dataset,)).fetchone();return r[0] if r else None
    def register(self,version,dataset,path,score,promote,meta):
        with self.connect() as db:db.execute('INSERT INTO versions VALUES(?,?,?,?,?,?,?)',(version,dataset,str(path),score,int(promote),json.dumps(meta,ensure_ascii=False),time.time()))
        self.log('model_version',{'version':version,'promoted':promote,'score':score})
