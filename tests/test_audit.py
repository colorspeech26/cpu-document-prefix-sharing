"""Negative controls: reject corruption and reject a changed token with a refreshed digest."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
class AuditNegativeControls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for directory in ('scripts','data'):
            shutil.copytree(ROOT/directory,self.root/directory)
        self.archive=self.root/'data/audit'
        self.filename='stage77_small_rows.jsonl'
    def run_audit(self):
        return subprocess.run([sys.executable,str(self.root/'scripts/audit.py')],capture_output=True,text=True)
    def test_digest_mismatch_rejected(self):
        p=self.archive/self.filename
        p.write_bytes(p.read_bytes()+b' ')
        proc=self.run_audit()
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('integrity mismatch',proc.stderr)
    def test_output_mismatch_rejected_after_digest_refresh(self):
        p=self.archive/self.filename
        rows=[json.loads(line) for line in p.read_bytes().splitlines()]
        row=next(x for x in rows if x['mode']==2)
        row['rows'][0]['tokens'].append(1)
        b=('\n'.join(json.dumps(x) for x in rows)+'\n').encode()
        p.write_bytes(b)
        m=self.archive/'manifest.json'
        obj=json.loads(m.read_bytes())
        obj['artifacts'][self.filename]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'rows':len(rows)}
        m.write_text(json.dumps(obj),encoding='utf-8')
        proc=self.run_audit()
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('E1 mismatch',proc.stderr)
if __name__=='__main__':
    unittest.main()
