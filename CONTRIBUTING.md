Contribution guidelines
=======================

Please use spaces
-----------------

While you are entitled to [your own
opinion](http://lea.verou.me/2012/01/why-tabs-are-clearly-superior/) this
project uses spaces instead of tabs. Even if you are geeky enough to care and
like [Silicon Valley](https://www.youtube.com/watch?v=SsoOG6ZeyUI) you should
know that [developers who use spaces make more
money](https://stackoverflow.blog/2017/06/15/developers-use-spaces-make-money-use-tabs/).
Also the use of spaces is strongly recommended by our beloved
[pep8](https://www.python.org/dev/peps/pep-0008/) standard.


Python
------

Code should be [pep8](https://www.python.org/dev/peps/pep-0008/)
compliant and pass
[pyflakes](https://pypi.python.org/pypi/pyflakes). (Eventually,
pep8/pyflakes will be added to the CI, at which point code *must* be
compliant.)

Any functions/functionality *must* be properly documented. This
includes [docstrings](https://en.wikipedia.org/wiki/Docstring) for
functions, classes, and modules that clearly describe the task
performed, the interface (where necessary), the output, and if
possible an example. hiphive uses [NumPy Style Python
Docstrings](http://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_numpy.html).

When in doubt ask the main developers. Also [the coding conventions from
ASE](https://wiki.fysik.dtu.dk/ase/development/python_codingstandard.html)
provide useful guidelines.


Unit tests
----------

Unit tests should be provided for all parts of the source code. When writing
unit tests follow the
[KISS principle](https://en.wikipedia.org/wiki/KISS_principle)
and aim to provide tests that are
* as small as possible
* as large as necessary
* as simple as possible
* as fast as possible


Commits/issues/merge requests
-----------------------------

When writing commit messages, generating issues, or submitting merge
requests, please use the following codes to identify the category of
your commit/issue/merge request.

* BLD: change related to building
* BUG: bug fix
* DATA: general data
* DOC: documentation
* ENH: enhancement
* MAINT: maintenance commit (refactoring, typos, etc.)
* STY: style fix (whitespace, PEP8)
* TST: addition or modification of tests
* REL: related to releases

Less common:
* API: an (incompatible) API change
* DEP: deprecate something, or remove a deprecated object
* DEV: development tool or utility
* FIG: images and figures
* REV: revert an earlier commit

The first line should not exceed 78 characters. If you require more
space, insert an empty line after the "title" and add a longer message
below. In this message, you should again limit yourself to 78
characters *per* line.

Hint: If you are using emacs you can use ``Meta``+``q``
[shortcut](https://shortcutworld.com/en/Emacs/23.2.1/linux/all) to
"reflow the text". In sublime you can achieve a similar effect by using
``Alt``+``q`` (on Linux)/ ``Alt``+``Cmd``+``q`` (on MacOSX).
