import lab, unittest
from unittest.mock import patch
class Tests(unittest.TestCase):
    def test_score(self):
        self.assertEqual(lab.metrics(15,5,12),[0,7,67])
        self.assertEqual(lab.metrics(3,5,12),[0,7,47])
        self.assertEqual(lab.metrics(5,5,12),[1,7,7])
        events=[dict(release='2025-01-03',documented_by='2024-12-01')]*2
        f=dict(week='2025-01-05',latest_input='2024-12-22',reported_M='111',ensemble_M='100',low_M='90',high_M='110')
        r=lab.score(events,[f])
        self.assertEqual((r['n'],r['verdict'],r['candidate']),(1,'inconclusive',[1,24,24]))
        with self.assertRaises(ValueError):
            lab.score([dict(events[0],documented_by='2025-01-01')],[f])
    def test_gates(self):
        self.assertEqual(lab.verdict(10,[.8,10,21],[.9,12,20]),'pass')
        for c in [[.8,12,20],[.9,13,20],[.9,12,21]]:
            self.assertEqual(lab.verdict(10,[.8,10,21],c),'fail')
        s=dict(stage='ready',protocol='release-v1')
        with patch.object(lab,'propose',return_value='abstain'):
            lab.transition(s,'propose','','123','tester')
        for action in ['accept','backtest']:
            with self.assertRaises(ValueError):lab.transition(s,action,'123','124','tester')
        with self.assertRaises(ValueError):lab.transition(dict(s,stage='review'),'accept','old','125','tester')
