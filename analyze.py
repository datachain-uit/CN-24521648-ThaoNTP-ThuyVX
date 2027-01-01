import csv, gzip, json, random, os, html, hashlib
from collections import defaultdict
from pathlib import Path
from opportunity import Detector
from baseline import Detector as Previous
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from scripted_capture import run

root = Path(__file__).resolve().parents[1]
cfg = json.loads((root/'config.json').read_text())
source = Path(os.environ['EVENTS'])
out = Path(os.environ['OUTPUT'])
W = cfg['window']
assert 400%W==0
labels = {'random0':'FC','random1':'CR','unident_s':'AA'}


def save(name, rows):
    path = out/name
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def traces(layout,partner):
    if partner=='Scripted':
        yield 'fixed',run(layout)
    else:
        for seed in range(1,4):
            file = source/f'results/mappo/self_play/{layout}/seed{seed}/trajectory_0.json.gz'
            with gzip.open(file,'rt') as f:
                yield f'seed{seed}',json.load(f)['states']


def capture(grid, states, t, data):
    history = []
    for j in range(max(0,t-4),t+1):
        step = states[j]
        players = ' • '.join(f"P{i} {tuple(p['position'])} hướng {tuple(p['orientation'])} cầm {(p['held_object'] or {}).get('name','∅')}" for i,p in enumerate(step['players']))
        objects = ', '.join(f"{o['name']} {tuple(o['position'])} {o.get('state') or ''}" for o in step['objects'])
        history.append(f"{j} | {players} | {objects}")
    cells = []
    for y,line in enumerate(grid):
        for x,k in enumerate(line):
            label = {'O':'Hành','X':'Quầy','D':'Đĩa','S':'Giao','P':'Nồi',' ':''}[k]
            for o in states[t]['objects']:
                if tuple(o['position'])==(x,y): label += ' '+o['name']+' '+str(o.get('state') or '')
            for i,p in enumerate(states[t]['players']):
                if tuple(p['position'])==(x,y):
                    label = 'P'+str(i)+{(1,0):'→',(-1,0):'←',(0,1):'↓',(0,-1):'↑'}[tuple(p['orientation'])]
            color = '#8ee3ce' if label.startswith('P') else '#eef3fa' if label else 'white'
            cells.append(f'<div style="background:{color}"><small>{x},{y}</small><br>{html.escape(label)}</div>')
    return f'<section><div class="grid" style="grid-template-columns:repeat({len(grid[0])},1fr)">'+''.join(cells)+'</div><pre>'+html.escape(chr(10).join(history))+'</pre><details><summary>Xem bằng chứng detector</summary><pre>'+html.escape(json.dumps(data,indent=2,ensure_ascii=False))+'</pre></details></section>'


def aggregate(windows, keys):
    groups = defaultdict(list)
    for row in windows:
        groups[tuple(row[k] for k in keys)].append(row)
    table = []
    for group,rows in groups.items():
        n = sum(r['count']>0 for r in rows)
        table.append(dict(**dict(zip(keys,group)),windows=len(rows),with_opportunity=n,
                          percent=round(100*n/len(rows),2),check='PASS' if n else 'ZERO'))
    return table


windows,episodes,candidates,archive = [],[],[],{}
changes,fc,old_cases = [],[],[]
fields = ['initiation','response','yield_choice','persistence']
reference = [('FC_SP_seed2',117,1),('CR_SP_seed2',376,1),('AA_SP_seed2',199,0),
             ('AA_SP_seed2',248,0),('FC_SP_seed1',348,1),('CR_SP_seed1',262,0),
             ('AA_SP_seed3',358,0),('AA_SP_seed3',105,0),('AA_SP_seed1',121,1),
             ('AA_SP_seed3',199,0)]
for partner in ('Scripted','SP'):
    for layout,label in labels.items():
        grid = [''.join(line) for line in OvercookedGridworld.from_layout_name(layout).terrain_mtx]
        for seed,states in traces(layout,partner):
            assert len(states)==401 and [s['timestep'] for s in states]==list(range(401))
            episode = f'{label}_{partner}_{seed}'
            archive[episode] = grid,states
            meta = dict(layout=label,partner=partner,episode=episode)
            mdp = OvercookedGridworld.from_layout_name(layout)
            detector = Detector(mdp,cfg)
            old = Previous(grid,cfg['radius'])
            prior = [r for st in states[:-1] for r in old.observe(st)]
            rows = [dict(**meta,**r) for s in states[:-1] for r in detector.observe(s)]
            assert len(rows)==len(prior)==800
            second = Detector(mdp,cfg)
            assert rows == [dict(**meta,**r) for st in states[:-1] for r in second.observe(st)]
            for a,b in zip(prior,rows):
                assert (a['t'],a['agent'])==(b['t'],b['agent'])
                b['baseline'] = a['opportunity']
                key = episode,b['t'],b['agent']
                if key in reference:
                    old_cases.append(dict(case=reference.index(key)+1,previous_choices=a['choices'],**b))
                if label=='FC' and b['agent']==0 and b['trigger']!='none':
                    fc.append(b)
            save(f'timesteps/{episode}.csv',rows)
            candidates.extend(r for r in rows if r['opportunity'])
            for scope in ('pair','P0','P1'):
                subset = [r for r in rows if scope=='pair' or scope=='P'+str(r['agent'])]
                marks = {r['t'] for r in subset if r['opportunity']}
                before = {r['t'] for r in subset if r['baseline']}
                changes.append(dict(**meta,scope=scope,old=len(before),new=len(marks),
                                    removed=len(before-marks),added=len(marks-before),
                                    old_windows=len({t//W for t in before}),new_windows=len({t//W for t in marks})))
                episodes.append(dict(**meta,scope=scope,opportunity_steps=len(marks),
                                     **{k:len({r['t'] for r in subset if r[k]}) for k in fields},
                                     agent_events=sum(r['opportunity'] for r in subset),
                                     choice_steps=len({r['t'] for r in subset if r['choice']}),
                                     conflict_steps=len({r['t'] for r in subset if r['yield_choice']})))
                for start in range(0,400,W):
                    n = len(marks.intersection(range(start,start+W)))
                    windows.append(dict(**meta,scope=scope,start=start,end_exclusive=start+W,
                                        **{k:len({r['t'] for r in subset if r[k] and start<=r['t']<start+W}) or 'NA' for k in fields},
                                        count=n,evidence='eligible' if n else 'NA'))

save('comparison.csv',changes)
assert len(old_cases)==10
save('previous_cases.csv',sorted(old_cases,key=lambda x:x['case']))
if fc: save('fc_p0.csv',fc)
save('episodes.csv',episodes)
save('windows.csv',windows)
pair = [r for r in windows if r['scope']=='pair']
assert len(pair)==12*(400//W)
tables = {}
for name,keys in [('summary',['layout','partner']),('by_layout',['layout']),('by_partner',['partner']),
                  ('by_agent',['layout','partner','scope'])]:
    tables[name] = aggregate(pair if name!='by_agent' else [r for r in windows if r['scope']!='pair'], keys)
    save(name+'.csv',tables[name])
for row in tables['summary']: print(row)
rng = random.Random(cfg['sample_seed'])
# One random case per nonempty cell, then sample the remaining pool without replacement.
sample = []
for group in tables['summary']:
    pool = [r for r in candidates if (r['layout'],r['partner'])==(group['layout'],group['partner'])]
    if pool: sample.append(rng.choice(pool))
remaining = [r for r in candidates if r not in sample]
sample.extend(rng.sample(remaining,min(len(remaining),cfg['sample_size']-len(sample))))
rng.shuffle(sample)
cards = ["""<!doctype html><meta charset="utf-8"><title>Kiểm tra cơ hội quyết định</title>
<style>body{max-width:1050px;margin:auto;font:16px system-ui;color:#172f49;padding:24px}
.grid{display:grid;gap:3px;background:#d7e2ec;padding:3px}.grid div{padding:6px;min-height:45px}
small{color:#506878}pre{white-space:pre-wrap;font-size:13px}h2{border-top:2px solid #278976;padding-top:18px}summary{cursor:pointer}</style>
<h1>Kiểm tra cơ hội quyết định</h1><p>Đọc lịch sử đến t. Xác định tác nhân kích hoạt, các lựa chọn khả thi, khả năng chờ hoặc nhường. Mở bằng chứng sau khi tự đánh giá. Ghi PASS, FAIL hoặc UNCERTAIN và lý do vào review.csv.</p>"""]
review = []
for n,r in enumerate(sample,1):
    grid,states = archive[r['episode']]
    cards.append(f"<h2>{n} · {r['episode']} · t={r['t']} · P{r['agent']}</h2>")
    cards.append(capture(grid,states,r['t'],r))
    review.append(dict(case=n,episode=r['episode'],t=r['t'],agent=r['agent'],verdict='',reason=''))
if review: save('review.csv',review)
(out/'review.html').write_text(''.join(cards),encoding='utf8')
status = dict(layout_check=all(r['with_opportunity']>0 for r in tables['by_layout']),
              zero_agents=[r for r in tables['by_agent'] if not r['with_opportunity']],
              zero_groups=[r for r in tables['summary'] if not r['with_opportunity']],
              sample_size=len(sample),manual_review='PENDING' if len(sample)==10 else 'INSUFFICIENT',
              config=cfg,source_sha256=hashlib.sha256((root/'src/opportunity.py').read_bytes()).hexdigest())
(out/'status.json').write_text(json.dumps(status,indent=2))
print(status)
