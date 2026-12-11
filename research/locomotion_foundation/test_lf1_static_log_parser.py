"""Host-only unittest log parser regressions."""
import unittest
from .lf1_static_log_parser import passed_tests,SCOPE_CASE,DIAG


class LF1StaticLogParserTest(unittest.TestCase):
    def test_interleaved_seed_scope_diagnostic_and_rejection(self):
        header='test_lf1_scope_exact_paths_and_bytes ('+SCOPE_CASE+')'
        row=DIAG+'{"runtime_authorized":false}'
        log=header+' ... '+row+'\n'+row+'\nok\n'
        self.assertEqual(passed_tests(log),[('test_lf1_scope_exact_paths_and_bytes',SCOPE_CASE)])
        self.assertEqual(len(passed_tests('test_a (synthetic.Case) ... ok\n'+log+'test_b (synthetic.Case)\nDocstring. ... ok\n')),3)
        for bad in (log.replace('\nok\n','\nFAIL\n'),log.replace('\nok\n','\n'),
                    log.replace('false','true'),log+log,log.replace(SCOPE_CASE,'synthetic.Case'),
                    log.replace('\n'+row,'',1),log.replace(row,DIAG+'{ "runtime_authorized":false}')):
            with self.assertRaises(ValueError):passed_tests(bad)
