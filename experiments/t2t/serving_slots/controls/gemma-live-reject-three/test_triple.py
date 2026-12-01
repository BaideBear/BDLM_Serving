import unittest
from triple import Triple


class Rule(unittest.TestCase):
    def test_votes(self):
        def run(seq):
            x = Triple()
            return [x.observe(block=b, tick=t, positions=[4], proposals=[v], probabilities=[p],
                              native=[n], excluded_ids={9}) for b,t,v,p,n in seq]
        base = [(0,t,7,.51,False) for t in range(3)]
        self.assertEqual(run(base), [(),(),(4,)])
        for broken in [(1,2,7,.51,False),(0,3,7,.51,False),(0,2,8,.51,False),
                       (0,2,7,.5,False),(0,2,7,.51,True)]:
            self.assertFalse(run(base[:2]+[broken])[-1])
        self.assertFalse(run([(0,t,9,.99,False) for t in range(3)])[-1])

    def test_no_measured_frontier_filter(self):
        x = Triple()
        for t in range(3):
            result=x.observe(block=0,tick=t,positions=[0,3],proposals=[1,2],probabilities=[.3,.8],
                             native=[False,False],excluded_ids=set())
        self.assertEqual(result,(3,))
        x.observe(block=0,tick=3,positions=[],proposals=[],probabilities=[],native=[],excluded_ids=set())
        self.assertFalse(x.observe(block=0,tick=4,positions=[3],proposals=[2],probabilities=[.8],
                                   native=[False],excluded_ids=set()))
