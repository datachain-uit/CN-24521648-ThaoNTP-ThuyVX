"""Online, state-only screening for the three onion layouts. No policy labels."""
from collections import deque
from event_extractor import extract_events

D = ((1,0),(-1,0),(0,1),(0,-1))


def add(p, d):
    return p[0]+d[0], p[1]+d[1]


def flood(floor, start, blocked=None):
    dist = {start: 0}
    todo = deque([start])
    while todo:
        p = todo.popleft()
        for d in D:
            q = add(p, d)
            if q in floor and q != blocked and q not in dist:
                dist[q] = dist[p]+1
                todo.append(q)
    return dist


def distance(dist, target):
    return min(dist.get(add(target,d), 999) for d in D)


def holding(player):
    return (player['held_object'] or {}).get('name')


def choices(s, i, tiles, floor):
    p, other = s['players'][i], s['players'][1-i]
    pos, peer = tuple(p['position']), tuple(other['position'])
    reach = flood(floor, pos, peer)
    theirs = flood(floor, peer, pos)
    board = {tuple(o['position']):o for o in s['objects']}
    pots = {q:board.get(q,{}).get('state') or ('onion',0,0)
            for q,k in tiles.items() if k=='P'}
    hand = holding(p)
    options = {}
    def offer(job, q):
        cost = distance(reach,q)
        if cost < 999:
            options.setdefault(job,{})[q] = cost
    def can_use(item, area):
        if item=='onion':
            return any(v[1]<3 and distance(area,q)<999 for q,v in pots.items())
        if item=='dish':
            return any(v[1]>0 and distance(area,q)<999 for q,v in pots.items())
        return any(k=='S' and distance(area,q)<999 for q,k in tiles.items())
    shared = [q for q,k in tiles.items() if k=='X' and q not in board
              and distance(reach,q)<999 and distance(theirs,q)<999]
    for q,k in tiles.items():
        if not hand:
            item = {'O':'onion','D':'dish'}.get(k)
            if k=='X' and q in board:
                item = board[q]['name']
            if item and (can_use(item,reach) or
                         (k!='X' and shared and can_use(item,theirs))):
                offer('get_'+item,q)
        elif k=='P':
            _,n,ticks = pots[q]
            if hand=='onion' and n<3:
                offer('fill_pot',q)
            if hand=='dish' and n==3 and ticks>=20:
                offer('plate_soup',q)
        elif k=='S' and hand=='soup':
            offer('serve',q)
        elif q in shared and not holding(other) and can_use(hand,theirs):
            offer('pass_'+hand,q)
    return options, reach


def infer(p, opts, prev):
    # A target must be uniquely supported by facing or progress.
    pos = tuple(p['position'])
    front = add(pos,p['orientation'])
    targets = [(job,q,c) for job,qs in opts.items() for q,c in qs.items()]
    direct = [(j,q) for j,q,c in targets if q==front]
    if direct:
        return direct[0]
    if not prev or prev['pos']==pos or prev['hand']!=holding(p):
        return None
    moves = [(j,q) for j,q,c in targets if c<prev['opts'].get(j,{}).get(q,-1)]
    if len(moves)==1:
        return moves[0]
    if moves and len({j for j,q in moves})==1:
        return moves[0][0], None
    return None


class Detector:
    def __init__(self, grid, radius=2):
        self.grid = grid
        self.tiles = {(x,y):k for y,row in enumerate(grid) for x,k in enumerate(row)}
        self.floor = {q for q,k in self.tiles.items() if k==' '}
        self.prev = None
        self.history = [None,None]
        self.pending = {}
        self.conflict = None
        self.radius = radius

    def observe(self, s):
        t = s['timestep']
        events = [] if self.prev is None else extract_events(
            self.prev,s,self.grid,t-1,pending=self.pending)
        current = []
        for i,p in enumerate(s['players']):
            opts, reach = choices(s,i,self.tiles,self.floor)
            old = self.history[i]
            pos = tuple(p['position'])
            done = [e.event for e in events if e.agent==i and e.event!='handoff']
            target = infer(p,opts,old)
            job = target[0] if target else None
            last = old['job'] if old else None
            # Bridge one ambiguous observation, never through a completed action.
            gap = 0 if job or done or not old else old['gap']+1
            if not job and not done and gap==1 and last in opts:
                job = last
            confirmed = bool(target and old and last==job and old['target'])
            switch = bool(target and last and last!=job)
            abandoned = bool(switch and not done and old['confirmed'] and last in opts)
            # A completed manipulation gives direct evidence of changed phase.
            changed = bool(switch or (done and old['hand'] != holding(p)))
            current.append(dict(pos=pos,hand=holding(p),opts=opts,job=job,target=target,
                                gap=gap,confirmed=confirmed,changed=changed,done=done,
                                abandoned=abandoned,front=add(pos,p['orientation'])))
        a,b = current
        near = sum(abs(x-y) for x,y in zip(a['pos'],b['pos']))<=self.radius
        clash = None
        if near and a['target'] and b['target'] and a['target'][1] is not None and a['target'][1]==b['target'][1]:
            q = a['target'][1]
            if self.tiles[q] in ('P','X'):
                clash = q
        elif near and a['front']==b['front'] and a['front'] in self.floor and all(
                c['target'] and c['target'][1] and
                distance(flood(self.floor,c['front']),c['target'][1]) <
                distance(flood(self.floor,c['pos']),c['target'][1]) for c in current):
            clash = a['front']
        rows = []
        for i,c in enumerate(current):
            peer = current[1-i]
            reasons = []
            if c['done']: reasons.append('completion')
            if c['abandoned']: reasons.append('abandonment')
            if peer['changed']: reasons.append('partner_change')
            tasks = sorted(c['opts'])
            # An alternative must advance a distinct stage of the meal.
            family = lambda j: {'fill_pot':'onion','plate_soup':'dish','serve':'soup'}.get(j,j.split('_')[-1])
            peer_family = family(peer['job']) if peer['job'] else peer['hand']
            complementary = [j for j in tasks if family(j)!=peer_family]
            choice = bool(reasons and len(tasks)>=2 and complementary)
            exits = [add(c['pos'],d) for d in D if add(c['pos'],d) in self.floor
                     and add(c['pos'],d) not in (peer['pos'],clash)]
            contest = bool(clash is not None and clash!=self.conflict and exits and tasks)
            if contest: reasons.append('conflict')
            rows.append(dict(t=t,agent=i,opportunity=int(choice or contest),
                             choice=int(choice),yield_choice=int(contest),
                             trigger='+'.join(reasons) or 'none',events=','.join(c['done']),
                             job=c['job'] or 'NA',target=str(c['target'][1]) if c['target'] else 'NA',
                             partner_job=peer['job'] or 'NA',hand=c['hand'] or 'empty',
                             choices='|'.join(tasks),complementary='|'.join(complementary),
                             targets=str({j:sorted(qs) for j,qs in c['opts'].items()}),
                             conflict=str(clash),exits=str(exits),position=str(c['pos']),
                             state='choice' if choice or contest else
                             'constrained' if reasons else 'executing' if c['job'] else 'uncertain'))
        self.prev,self.history,self.conflict = s,current,clash
        return rows
