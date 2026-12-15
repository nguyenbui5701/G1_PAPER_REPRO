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

    def test_interleaved_r3_diagnostics_exact_completion(self):
        from .lf1_static_log_parser import R3_CASE,R3_SEED_TEST,R3_BOOT_TEST,R3_MOCK
        row=DIAG+'{"runtime_authorized":false}'
        seed=R3_SEED_TEST+' ('+R3_CASE+') ... '+row+'\n'+row+'\nok\n'
        boot=R3_BOOT_TEST+' ('+R3_CASE+') ... '+'\n'.join(R3_MOCK*8)+'\nok\n'
        self.assertEqual(passed_tests(seed+boot),[(R3_SEED_TEST,R3_CASE),(R3_BOOT_TEST,R3_CASE)])
        for bad in (seed.replace('false','true'),seed.replace('\n'+row,'',1),
                    boot.replace(R3_CASE,'synthetic.Case'),boot.replace('\n'+R3_MOCK[1],'',1),
                    boot.replace(R3_MOCK[2], 'R3_FINAL_HELD_HOST {"runtime_authorized":true}',1),
                    boot.replace('\nok\n','\nFAIL\n'),boot+boot):
            with self.assertRaises(ValueError):passed_tests(bad)

        # Actual v2.4.7 merged stdout/stderr: profiles may appear before
        # the explicit unittest completion; never accept a failed test.
        import json
        from .lf1_static_log_parser import CANDIDATE_CASE,GEOMETRY,R2_DIAG
        encode=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'))
        profile=GEOMETRY+encode(dict(control=0,elapsed_ns=175515,forward=0,
            min_forecast_gap=.1,risk_lanes=[],shard='tmppky9l30x'))
        name='test_wp2_pinned_solver_projection'
        log=name+' ('+CANDIDATE_CASE+') ... '+profile+'\n'+profile+'\nok\n'
        self.assertEqual(passed_tests(log),[(name,CANDIDATE_CASE)])
        for bad in (log.replace('\nok\n','\nFAIL\n'),log.replace('\nok\n','\n'),
                    log.replace(CANDIDATE_CASE,'synthetic.Case'),
                    log.replace(GEOMETRY,'UNKNOWN '),log.replace('175515','-1'),
                    log.replace('"forward":0','"forward":true'),log+log):
            with self.assertRaises(ValueError):passed_tests(bad)
        # A point PASS marker is never a unittest completion.
        point='WP5_SCAN_POINT_HOST_RECHECK_PASS step=0'
        mixed=log.replace('\n'+profile+'\n','\n'+point+'\n'+profile+'\n')
        self.assertEqual(passed_tests(mixed),[(name,CANDIDATE_CASE)])
        for bad in (mixed.replace('step=0','step=10'),mixed.replace('step=0','step=-1'),
                    mixed.replace(point,point+' unexpected'),mixed.replace(name,'test_other'),
                    mixed.replace(point,point+'\n'+point),
                    mixed.replace('\nok\n','\nFAIL\n'),mixed.replace('\nok\n','\n')):
            with self.assertRaises(ValueError):passed_tests(bad)
        available=dict(disposition='R2_BINARY_UNAVAILABLE_RETAINED_METADATA_NO_HISTORICAL_REPLAY',
            historical_replay_verified=False,original_manifest_verified=True,partial_zip_present=False,
            missing_members=['slot/x%02d'%i for i in range(55)],
            present_members=['outer/a','outer/b','outer/c','slot/meta_00.json'],
            retry_allowed=False,runtime_authorized=False,surviving_outer_files=3,verified_metadata=4)
        availability=R2_DIAG+encode(available)
        extended=seed.replace('\nok\n','\n'+availability+'\nok\n')
        self.assertEqual(passed_tests(extended),[(R3_SEED_TEST,R3_CASE)])
        for bad in (extended.replace('historical_replay_verified":false','historical_replay_verified":true'),
                    extended.replace('\nok\n','\nERROR\n'),
                    extended.replace('\n'+availability,'\n'+availability+'\n'+availability),
                    extended.replace('"slot/x00",','')):
            with self.assertRaises(ValueError):passed_tests(bad)

