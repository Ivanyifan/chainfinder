"""Synthetic integration tests: mock provenance and distinct failure states."""
import json
from pathlib import Path
import tempfile
import unittest

from chainfinder.mock_model import run_demo


class MockDemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('data','pipeline/prompts','pipeline/schemas'):
            (self.root/name).mkdir(parents=True)
        self.text = 'SYNTHETIC FIXTURE. GE Vernova secured an order from Springfield City Utilities for mock transformers.'
        self.write('data/corpus.json',[dict(id='gev_cityutilities_20250328',title='SYNTHETIC FIXTURE',text=self.text,
                    url='https://example.invalid/mock-fixture',published_date='2026-01-01',accessed_at='2026-11-22',
                    company='GE Vernova',source_type='synthetic_test_fixture')])
        self.write('data/entities.json',[{'name':'GE Vernova','aliases':[]},{'name':'Springfield City Utilities','aliases':[]}])
        for name in ('extract','verify'):
            (self.root/f'pipeline/prompts/{name}.md').write_text('Synthetic fixture prompt.',encoding='utf-8')
        for name in ('extraction','verification'):
            self.write(f'pipeline/schemas/{name}.schema.json',{'type':'object'})
        self.config=self.root/'pipeline/config.json'
        self.write('pipeline/config.json',{
            'corpus_path':'data/corpus.json','entities_path':'data/entities.json',
            'retrieval':{'methods':['bm25'],'top_k':1,'seeds':[{'id':'q','query':'transformers','company':None}]},
            'execution':{'network_enabled':False},
        })

    def write(self,name,value):
        (self.root/name).write_text(json.dumps(value),encoding='utf-8')

    def run_scenario(self,scenario):
        return run_demo('mock-test-'+scenario,scenario,self.config,self.root)

    def test_normal_preserves_mock_identity_and_does_not_change_source(self):
        before=(self.root/'data/corpus.json').read_bytes()
        result=self.run_scenario('normal')
        self.assertEqual(result['outcome'],'completed_mock_workflow')
        self.assertEqual(result['api_calls'],0)
        self.assertTrue(result['pipeline']['simulation'])
        self.assertTrue(result['pipeline']['integrity_ok'])
        run=Path(result['pipeline']['run_dir'])
        row=json.loads((run/'machine_relations.json').read_text())[0]
        self.assertEqual(row['label_source'],'mock')
        self.assertEqual(row['verification_status'],'mock_supported')
        self.assertTrue(row['extraction']['model_id'].startswith('mock/'))
        self.assertTrue(row['verification']['model_id'].startswith('mock/'))
        self.assertEqual(before,(self.root/'data/corpus.json').read_bytes())
        self.assertFalse((self.root/'pipeline/runs').exists())

    def test_empty_is_a_completed_empty_workflow(self):
        result=self.run_scenario('empty')
        self.assertEqual(result['outcome'],'completed_mock_workflow')
        self.assertEqual(result['pipeline']['counts']['machine_relations'],0)
        self.assertEqual(result['simulated_verification_responses'],0)
        self.assertEqual(result['pipeline']['label_source'],'mock')

    def test_uncertain_is_quarantined_not_supported(self):
        result=self.run_scenario('uncertain')
        self.assertEqual(result['pipeline']['counts']['machine_relations'],0)
        self.assertEqual(result['pipeline']['counts']['quarantined'],1)
        run=Path(result['pipeline']['run_dir'])
        row=json.loads((run/'quarantine.json').read_text())[0]
        self.assertEqual(row['label_source'],'mock')
        self.assertEqual(row['verification_status'],'quarantined')

    def test_invalid_quote_fails_without_partial_import(self):
        result=self.run_scenario('invalid-quote')
        self.assertEqual(result['outcome'],'mock_error')
        self.assertEqual(result['error_type'],'ValueError')
        self.assertEqual(result['pipeline']['stages']['extraction']['recorded_status'],'pending')
        self.assertFalse((Path(result['pipeline']['run_dir'])/'machine_relations.json').exists())

    def test_timeout_stays_error_instead_of_empty_success(self):
        result=self.run_scenario('timeout')
        self.assertEqual(result['outcome'],'mock_error')
        self.assertEqual(result['error_type'],'TimeoutError')
        self.assertEqual(result['pipeline']['status'],'prepared')
        run=Path(result['pipeline']['run_dir'])
        self.assertFalse((run/'extractor_responses.jsonl').exists())
        self.assertFalse((run/'machine_relations.json').exists())

    def test_existing_run_cannot_be_overwritten(self):
        self.run_scenario('normal')
        with self.assertRaises(FileExistsError):
            self.run_scenario('normal')


if __name__=='__main__':
    unittest.main()
