"""Development rules. All evidence ends at state t."""
from event_extractor import extract_events
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
from zsceval.envs.overcooked.script_agent.utils import bfs, compute_valid_map
from baseline import D, add, holding, infer, flood, distance


def family(job):
    return {'fill_pot':'onion','plate_soup':'dish','serve':'soup'}.get(job,(job or '').split('_')[-1])


def needs(counts, stock, capacity=3, dish_min=3):
    return {'onion':max(0,sum(capacity-n for n in counts)-stock.count('onion')),
            'dish':max(0,sum(n>=dish_min for n in counts)-stock.count('dish'))}


def options(mdp, s, dish_min):
    state = OvercookedState.from_dict(s)
    dist = [bfs(mdp,state,i)[0] for i in range(2)]
    def accessible(i,q):
        return dist[i][q[1],q[0]]>=0
    def targets(i,k,item):
        mask = compute_valid_map(mdp,state,i,k,[item])
        return {q for tile in k for q in mdp.terrain_pos_dict[tile]
                if mask[q[1],q[0]] and accessible(i,q)}
    pots = {q:state.get_object(q).state[1] if state.has_object(q) else 0
            for q in mdp.terrain_pos_dict['P']}
    hands = [holding(p) for p in s['players']]
    # Count stock only if a player can reach both the object and a relevant pot.
    def use(i,item):
        if item=='soup':
            return any(accessible(i,q) for q in mdp.terrain_pos_dict['S'])
        return any(accessible(i,q) and (n>=dish_min if item=='dish' else n<mdp.num_items_for_soup)
                   for q,n in pots.items())
    def usable(i,item):
        return use(i,item) or (shared and use(1-i,item))
    shared = targets(0,'X','empty') & targets(1,'X','empty')
    stock = [h for i,h in enumerate(hands) if h and usable(i,h)]
    for q,o in state.objects.items():
        if q not in pots and any(accessible(i,q) and use(i,o.name) for i in range(2)):
            stock.append(o.name)
    demand = needs(list(pots.values()),stock,mdp.num_items_for_soup,dish_min)
    all_opts = []
    for i,h in enumerate(hands):
        opts = {}
        def offer(job,qs):
            if qs:
                opts[job] = {q:int(dist[i][q[1],q[0]])-1 for q in sorted(qs)}
        if h is None:
            for item,k in [('onion','O'),('dish','D'),('soup',None)]:
                qs = targets(i,'X',item) if use(i,item) else set()
                if k and demand[item] and usable(i,item):
                    qs |= targets(i,k,item)
                offer('get_'+item,qs)
        else:
            if h=='onion':
                offer('fill_pot',targets(i,'P','can_put'))
            if h=='dish':
                offer('plate_soup',targets(i,'P','soup'))
            if h=='soup':
                offer('serve',targets(i,'S','can_put'))
            if hands[1-i] is None and use(1-i,h):
                offer('pass_'+h,shared)
        all_opts.append(opts)
    return all_opts,demand


def decide(c,peer,allow_wait):
    jobs = sorted(c['opts'])
    pf = family(peer['job']) or peer['hand']
    complement = [j for j in jobs if pf and family(j)!=pf]
    # A handoff is complementary when the other player can receive it.
    complement += [j for j in jobs if j.startswith('pass_') and j not in complement]
    trigger = c['done'] or c['abandoned'] or peer['changed']
    distinct = len(jobs)>=2
    # Defer only if an uncommitted partner can take over the same useful job.
    wait = bool(allow_wait and trigger and not c['hand'] and not c['job'] and
                not peer['job'] and not peer['hand'] and any(set(c['opts'][j]) & set(peer['opts'][j]) for j in set(jobs).intersection(peer['opts'])))
    init = bool(trigger and not c['job'] and not c['hand'] and
                (wait or (distinct and (not pf or complement))))
    response = bool(peer['changed'] and distinct and complement and
                    any(j!=c['job'] for j in complement))
    persist = bool(peer['changed'] and c['job'] in jobs and
                   any(j!=c['job'] for j in jobs))
    return init,response,persist,wait,complement


class Detector:
    def __init__(self, mdp, cfg):
        self.mdp,self.cfg = mdp,cfg
        self.floor = set(mdp.get_valid_player_positions())
        self.prev,self.pending,self.history,self.conflict = None,{},[None,None],None

    def observe(self,s):
        t = s['timestep']
        ev = [] if self.prev is None else extract_events(self.prev,s,self.mdp,t-1,pending=self.pending)
        opts,demand = options(self.mdp,s,self.cfg['dish_min'])
        current = []
        for i,p in enumerate(s['players']):
            old = self.history[i]
            done = [e.event for e in ev if e.agent==i and e.event!='handoff']
            target = infer(p,opts[i],old)
            job = target[0] if target else None
            last = old['job'] if old else None
            confirmed = bool(target and old and old['target'] and last==job)
            switch = bool(last and job and last!=job)
            abandoned = bool(switch and not done and old['confirmed'] and last in opts[i])
            changed = bool(switch or (done and holding(p)!=old['hand']))
            pos = tuple(p['position'])
            current.append(dict(pos=pos,front=add(pos,p['orientation']),hand=holding(p),
                                opts=opts[i],job=job,done=done,target=target,changed=changed,
                                confirmed=confirmed,abandoned=abandoned))
        a,b = current
        clash = None
        if (a['target'] and b['target'] and
            sum(abs(x-y) for x,y in zip(a['pos'],b['pos']))<=self.cfg['radius']):
            q = a['target'][1]
            if q and q==b['target'][1] and self.mdp.get_terrain_type_at_pos(q) in 'PX':
                clash = q
            elif a['front']==b['front'] and a['front'] in self.floor and all(
                c['target'][1] and distance(flood(self.floor,c['front']),c['target'][1]) <
                distance(flood(self.floor,c['pos']),c['target'][1]) for c in current):
                clash = a['front']
        rows = []
        for i,c in enumerate(current):
            peer = current[1-i]
            init,react,persist,wait,comp = decide(c,peer,self.cfg['allow_wait'])
            exits = [add(c['pos'],d) for d in D if add(c['pos'],d) in self.floor
                     and add(c['pos'],d) not in (peer['pos'],clash)]
            yieldable = bool(clash and clash!=self.conflict and exits and not any('put_on_counter' in x['done'] for x in current))
            reasons = [name for name,flag in [('completion',c['done']),('abandonment',c['abandoned']),
                        ('partner_change',peer['changed']),('conflict',yieldable)] if flag]
            opportunity = init or react or persist or yieldable
            rows.append(dict(t=t,agent=i,opportunity=int(opportunity),choice=int(init or react or persist),
                initiation=int(init),response=int(react),yield_choice=int(yieldable),persistence=int(persist),
                wait_option=int(wait),trigger='+'.join(reasons) or 'none',events=','.join(c['done']),
                job=c['job'] or 'NA',partner_job=peer['job'] or 'NA',hand=c['hand'] or 'empty',
                choices='|'.join(sorted(c['opts'])),complementary='|'.join(comp),
                targets=str({j:sorted(qs) for j,qs in c['opts'].items()}),
                onion_needed=demand['onion'],dish_needed=demand['dish'],position=str(c['pos']),
                conflict=str(clash),exits=str(exits),state='choice' if opportunity else
                'constrained' if reasons else 'executing' if c['job'] else 'uncertain'))
        self.prev,self.history,self.conflict = s,current,clash
        return rows
