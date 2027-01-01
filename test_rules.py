import unittest
from opportunity import decide, needs, options, Detector
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld


def person(*jobs):
    return dict(opts={j:{(0,1):0} for j in jobs},hand=None,job=None,changed=False,
                done=[],abandoned=False)


class OpportunityChecks(unittest.TestCase):
    def test_stock(self):
        self.assertEqual(needs([3,0],['dish'])['dish'],0)
        self.assertEqual(needs([2,3],['dish'])['dish'],0)
        self.assertEqual(needs([3,3],['dish'])['dish'],1)
        self.assertEqual(needs([2,3],['onion'])['onion'],0)

    def test_wait_requires_real_alternative(self):
        a,b = person('get_onion'),person()
        a['done']=['deliver_soup']
        self.assertFalse(decide(a,b,True)[0])
        self.assertTrue(decide(a,person('get_onion'),True)[0])
        self.assertFalse(decide(a,person('get_onion'),False)[0])

    def test_executing(self):
        a,b = person('get_dish','get_onion'),person()
        a['job']='get_onion'
        self.assertFalse(any(decide(a,b,True)[:3]))
        b.update(changed=True,hand='onion')
        self.assertEqual(decide(a,b,True)[:3],(False,True,True))

    def test_fc(self):
        m = OvercookedGridworld.from_layout_name('random0')
        s = m.get_standard_start_state().to_dict()
        choices,_ = options(m,s,3)
        self.assertIn('get_onion',choices[1])
        self.assertNotIn('get_dish',choices[1])
        self.assertFalse(choices[0])
        s['objects']=[dict(name='soup',state=['onion',3,9],position=[3,0]),
                      dict(name='dish',position=[2,2],state=None)]
        choices,demand = options(m,s,3)
        self.assertEqual(demand['dish'],0)
        self.assertIn('get_dish',choices[0])
        self.assertNotIn('get_dish',choices[1])
