"""Scoring must not hide unpaired settings, stale cache or truncated replies."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from fidelity_compare import compare


class Paired(unittest.TestCase):
    def make(self, directory, salt, answer='39', cached=0, seed=42, complete=True):
        file=directory/salt
        row=dict(name='bounded_reasoning',expected='39',cached_tokens=cached,deduplicated_tokens=0,
                 payload=dict(model='local',seed=seed,cache_salt=salt),
                 response=dict(model='local',choices=[dict(index=0,finish_reason='stop',
                               message=dict(role='assistant',content=answer))]))
        file.write_text(json.dumps(dict(models=dict(local=dict(rows=[row],completed=complete,errors=0,skipped=0)))))
        return file

    def test_clean_and_same_prompt_only(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            first=self.make(directory,'a')
            self.assertEqual(compare([first,self.make(directory,'b')])['equal'],1)
            self.assertEqual(compare([first,self.make(directory,'c',answer=' 39')])['equal'],0)
            self.assertEqual(compare([first,self.make(directory,'d',cached=2)])['comparable'],0)
            self.assertEqual(compare([first,self.make(directory,'e',seed=7)])['comparable'],0)
            with self.assertRaises(ValueError):
                compare([first,self.make(directory,'f',complete=False)])
