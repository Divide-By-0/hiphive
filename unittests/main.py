import os
import sys
import unittest
from glob import glob
from hiphive.io.logging import hiphive_logger


class ScriptTestCase(unittest.TestCase):
    def __init__(self, methodname='testfile', filename=None):
        unittest.TestCase.__init__(self, methodname)
        self.filename = filename

    def testfile(self):
        try:
            with open(self.filename) as fd:
                exec(compile(fd.read(), self.filename, 'exec'), {})
        except KeyboardInterrupt:
            raise RuntimeError('Keyboard interrupt')
        except ImportError as ex:
            module = ex.args[0].split()[-1].replace("'", '').split('.')[0]
            if module in ['scipy', 'matplotlib']:
                raise unittest.SkipTest('no {} module'.format(module))
            else:
                raise

    def id(self):
        return self.filename

    def __str__(self):
        return self.filename.split('test/')[-1]

    def __repr__(self):
        return "ScriptTestCase(filename='%s')" % self.filename


def find_script_tests(suite, script_dir):

    files = glob(script_dir + '/*')
    tests = []
    for f in files:
        if f.endswith('.py'):
            tests.append(f)

    tests.sort()
    for test in tests:
        if test.endswith('__.py'):
            continue
        test = ScriptTestCase(filename=os.path.abspath(test))
        print(test)
        suite.addTest(test)


if __name__ == "__main__":

    # Remove all hiphive output
    hiphive_logger.setLevel(120)  # argh

    # Find testing dirs
    main_dir = os.path.dirname(__file__)
    unittest_dir = os.path.join(main_dir, 'unittests')
    integration_dir = os.path.join(main_dir, 'integration_tests')

    # Collect tests
    suite = unittest.TestLoader().discover(unittest_dir, pattern="*.py")
    find_script_tests(suite, integration_dir)

    # Run tests
    unittest.TextTestRunner(stream=sys.stdout, verbosity=1).run(suite)
