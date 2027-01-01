import unittest
from baseline import Detector, choices


def state(t, x=1, right=3):
    return dict(timestep=t, objects=[], players=[
        dict(position=[x,1],orientation=[1,0],held_object=None),
        dict(position=[right,1],orientation=[-1,0],held_object=None)])


class Checks(unittest.TestCase):
    def test_forced(self):
        d = Detector(['XXXXX','O P O','XXXXX'])
        rows = d.observe(state(0))
        self.assertFalse(any(r['opportunity'] for r in rows))
        self.assertNotIn('get_dish',rows[0]['choices'])

    def test_conflict_onset(self):
        d = Detector(['XXXXX','O X O','X   X','XXXXX'])
        def snapshot(t):
            s = state(t)
            s['objects']=[dict(name='onion',position=[2,1])]
            return s
        # The onion has no usable pot, so it is not a feasible target.
        self.assertFalse(any(r['opportunity'] for r in d.observe(snapshot(0))))
        d = Detector(['XXXXX','O X O','X   X','XXPXX'])
        self.assertTrue(all(r['yield_choice'] for r in d.observe(snapshot(0))))
        self.assertFalse(any(r['yield_choice'] for r in d.observe(snapshot(1))))

    def test_completion_and_execution(self):
        d = Detector(['XXXXX','O P O','X   X','XDXDX'])
        s = state(0)
        s['players'][0]['held_object'] = dict(name='onion',position=[1,1])
        self.assertFalse(any(r['opportunity'] for r in d.observe(s)))
        q = state(1)
        q['objects']=[dict(name='soup',position=[2,1],state=['onion',1,0])]
        rows = d.observe(q)
        self.assertTrue(rows[0]['choice'])
        self.assertIn('partner_change',rows[1]['trigger'])
        q = dict(q,timestep=2)
        self.assertFalse(any(r['choice'] for r in d.observe(q)))
