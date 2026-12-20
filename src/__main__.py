"""Zipapp entry. Direct file execution is unsupported. See run.sh."""
import sys
import os
from pathlib import Path
import time


def run():
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and
            not sys.flags.optimize and __loader__ and hasattr(__loader__,"archive")):
        raise SystemExit("Use the released archive with -I -B -S, no optimization.")
    if sys.argv[1:]==["selfcheck"]:
        import unittest
        import sanity
        result=unittest.TextTestRunner(verbosity=2).run(
            unittest.defaultTestLoader.loadTestsFromModule(sanity))
        if not result.wasSuccessful() or result.testsRun<15:
            raise SystemExit(2)
        print("SELF_CHECK_OK","synthetic only",result.testsRun,flush=True)
        return
    if sys.argv[1:]==["countercheck"]:
        import countercheck
        countercheck.run()
        return
    import pipeline
    try:
        import host
        import inputs
        from server.symbolic import require
        require(len(sys.argv)==4,"arguments")
        _,mode,release,count=sys.argv
        require(mode in ("preflight","pilot","verify-pilot","verify",*inputs.NAMES) and
                count in ("1","2","3","4"),"stage arguments")
        artifact=Path(os.path.abspath(sys.argv[0]))
        require(artifact.name=="e123.pyz" and Path(__loader__.archive).resolve()==artifact,
                "not the released zipapp")
        proto=host.entry(artifact,release)
        host.restrict(artifact,mode)
        stamp=time.monotonic()
        print("START",mode,release,proto,time.strftime("%FT%TZ",time.gmtime()),flush=True)
        pipeline.stage(mode,release,proto,int(count))
        host.check_limits()
        print("OK",mode,round(time.monotonic()-stamp,3),"s",time.strftime("%FT%TZ",time.gmtime()),flush=True)
    except BaseException as exc:
        pipeline.error(exc)
        raise SystemExit(2) from None


if __name__=="__main__":
    run()
