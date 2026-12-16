"""CPU-only evidence integrity checks. An RC failure is valid evidence."""
import hashlib, unittest, json, csv, math, itertools
from pathlib import Path
from analyze import A,P,quality,analyze,read

class Evidence(unittest.TestCase):
    def test_protocol_independent(self):
        prior=json.loads(Path('cases.json').read_text())
        shapes=P['rms_shapes']
        self.assertEqual(len(shapes),len(set(map(tuple,shapes))))
        for s in shapes:
            self.assertNotIn(s,prior['tune']+prior['holdout'])
        old={r['question'] for r in read('clean/quality')}
        self.assertFalse(old.intersection(P['questions']))

    def test_quality_rule(self):
        x=dict(n=100,flips=[dict(margin=0)],rms=.01,kl=.00001,max_abs=.04)
        self.assertTrue(quality([x])['passed'])
        x['flips'][0]['margin']=.2
        self.assertFalse(quality([x])['passed'])
        x['flips']=[]
        x['rms']=.05
        self.assertFalse(quality([x])['passed'])

    def test_clean(self):
        self.assertIn('No broken requirements found.',(A/'logs/clean.log').read_text())
        self.assertIn('OK',(A/'clean/test.log').read_text())
        self.assertIn('OK',(A/'clean/regression.log').read_text())
        self.assertIn('ModelServe, quality and CSV counts OK',(A/'clean/audit.log').read_text())
        with (A/'clean/micro.csv').open(encoding='utf8',newline='') as f:
            data=list(csv.DictReader(f))
        self.assertEqual(len(data),396)
        self.assertEqual(sum(r['passed']=='True' for r in data),360)
        self.assertEqual(sum('group size 7' in r['error'] for r in data),36)

    def test_provenance(self):
        refs=json.loads((A/'sources.json').read_text())
        for meta in refs.values():self.assertRegex(meta['sha'],r'^[0-9a-f]{40}$')
        digest=hashlib.sha256(Path('third_party/flag_gems/LICENSE').read_bytes()).hexdigest()
        self.assertEqual(digest,refs['flagos-ai/FlagGems']['license_files']['LICENSE'])
        for name,expected in json.loads((A/'frozen.json').read_text()).items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(),expected,name)

    def test_recompute(self):
        data=analyze()
        # Compare all decisions and metrics, tolerating libm last-bit differences.
        def same(a,b):
            if isinstance(a,dict):
                self.assertEqual(set(a),set(b))
                for k in a:same(a[k],b[k])
            elif isinstance(a,list):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):same(x,y)
            elif isinstance(a,float):
                self.assertTrue(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10))
            else:self.assertEqual(a,b)
        same(data,json.loads((A/'summary.json').read_text(encoding='utf8')))
        self.assertEqual(data['layers']['eager-control']['worst_logit'],0)
        self.assertEqual(data['layers']['KF']['flip_steps'],[13])
        self.assertEqual(data['layers']['KF']['step13'],data['layers']['fp32-control']['step13'])

if __name__=='__main__':unittest.main()
