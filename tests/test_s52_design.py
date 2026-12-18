import unittest

from scripts.s52_design import evaluate, matrix


def fixture(stage):
    keys = list(matrix(stage))
    if stage == 'confirm':
        keys += list(matrix('bridge'))
    rows = {}
    for k in keys:
        x = {'V_OUT': 1, 'K0': -1}.get(k[1], 0)
        rows[k] = dict(HOTA=60+x, AssA=45+x, DetA=80, IDF1=60, IDSW=100,
                       FP=20, FN=30, Frag=1, MOTA=90)
    return rows


class Design(unittest.TestCase):
    def test_coverage(self):
        for stage, n in [('dev8',22), ('bridge',18), ('confirm',30)]:
            self.assertEqual(len(set(matrix(stage))),n)
            rows = fixture(stage)
            rows.pop(next(iter(rows)))
            with self.assertRaises(ValueError):
                evaluate(stage, rows)

    def test_no_winner_substitution(self):
        rows = fixture('dev8')
        self.assertTrue(evaluate('dev8',rows)[0]['passed'])
        rows[73,'V_HALF','HYBRID','AUTO']['HOTA'] = 80
        rows[73,'V_OUT','HYBRID','AUTO']['IDSW'] += 1
        self.assertFalse(evaluate('dev8',rows)[0]['passed'])
        rows[73,'V_OUT','HYBRID','AUTO']['IDSW'] = 100
        rows[73,'V_OUT','HYBRID','FIXED']['HOTA'] = 60
        self.assertFalse(evaluate('dev8',rows)[0]['passed'])

    def test_seed_block_and_bridge(self):
        rows = fixture('confirm')
        rows[13,'BASE','PLAIN','AUTO']['HOTA'] += .5
        rows[37,'BASE','PLAIN','AUTO']['HOTA'] -= .5
        self.assertEqual(evaluate('confirm',rows)[0],dict(reference="HYBRID",passed=True))
        rows[73,'BASE','PLAIN','AUTO']['HOTA'] += 1
        self.assertEqual(evaluate('confirm',rows)[0],dict(reference="PLAIN",passed=False))
        rows = fixture('bridge')
        rows[37,'K0','HYBRID','FIXED']['HOTA'] = 62
        self.assertEqual(evaluate('bridge',rows)[0],dict(PLAIN=True, HYBRID=False))

    def test_invalid_score_and_exact_gate(self):
        rows = fixture('dev8')
        row = rows[73,'V_OUT','HYBRID','AUTO']
        row['HOTA'] = 60.75
        self.assertTrue(evaluate('dev8',rows)[0]['passed'])
        row['HOTA'] = float('nan')
        with self.assertRaises(ValueError):
            evaluate('dev8',rows)
