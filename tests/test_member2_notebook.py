import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class NotebookStructure(unittest.TestCase):
    def test_portable_and_unexecuted(self):
        notebook=json.loads((ROOT/'notebooks/02_lsh_experiments.ipynb').read_text(encoding='utf8'))
        tags={}
        for cell in notebook['cells']:
            if cell['cell_type']!='code':continue
            tags[cell['metadata']['tags'][0]]=cell['source']
            tree=ast.parse(cell['source'])
            self.assertEqual(cell['outputs'],[])
            self.assertIsNone(cell['execution_count'])
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):self.assertFalse((node.module or '').startswith('src'))
        self.assertIn('RUN_FULL = False',tags['configuration'])
        self.assertIn('(1, 20)',tags['configuration'])
        for tag,file in [('shared-core','src/lsh_core.py'),('shared-workflow','src/member2_workflow.py'),('shared-checks','src/member2_checks.py')]:
            text=(ROOT/file).read_text(encoding='utf8')
            self.assertIn(hashlib.sha256(text.encode()).hexdigest(),tags[tag].splitlines()[0])
        self.assertIn('enabled=RUN_FULL',tags['full-run'])


class SelectionTests(unittest.TestCase):
    def test_requires_all_seeds_and_evidence(self):
        from src.member2_workflow import choose_winner
        def record(seed,b,r,seconds,recall=.95,n=100):
            return {'seed':seed,'bands':b,'rows':r,'status':'complete','precision_check':True,
                'exact_recall':{'denominator':n,'recall':recall},'known_recall':{'denominator':n,'recall':recall},
                'search_with_hash_seconds':seconds,'candidates':10}
        runs=[record(s,5,4,2) for s in [42,43,44]]
        self.assertEqual(choose_winner(runs,[(5,4)],[42,43,44]),[5,4])
        self.assertIsNone(choose_winner(runs[:2],[(5,4)],[42,43,44]))
        runs[1]['exact_recall']['recall']=.94
        self.assertIsNone(choose_winner(runs,[(5,4)],[42,43,44]))
        runs=[record(s,5,4,2,n=99) for s in [42,43,44]]
        self.assertIsNone(choose_winner(runs,[(5,4)],[42,43,44]))

    def test_config_alias(self):
        from src.config import PipelineConfig
        config=PipelineConfig();config.num_hash_tables=10;config.rows_per_band=2
        self.assertEqual((config.bands,config.signature_length),(10,20))

    def test_discovery_ambiguity(self):
        from src.member2_workflow import discover_input
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name in ['a','b']:
                folder=root/name/'arxiv_full_k3';folder.mkdir(parents=True);(folder/'part.parquet').touch()
            with self.assertRaises(ValueError):discover_input(root=root)


if __name__=='__main__':unittest.main()
