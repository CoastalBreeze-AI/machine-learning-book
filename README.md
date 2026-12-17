# Machine Learning: Foundations, Algorithms, and Practice — Code

The code for *Machine Learning: Foundations, Algorithms, and Practice*, by Kevin A. Lee, PhD, Book 3 of the Computer Science Series. The book teaches machine learning by building a small library, `tinyml`, from scratch in Python and NumPy, from linear models and trees to neural networks, Transformers, reinforcement learning, and production systems.

This repository matches the **first printing, 2026**. Corrections are listed in [ERRATA.md](ERRATA.md).

## What's here

| Item | Contents |
|---|---|
| `tinyml/` | The complete library: 24 modules and an empty `__init__.py`. Each module is the concatenation of its listings, in chapter order (Appendix A, Table A.1) |
| `tests/` | The library's tests, one file per chapter from 3 to 16 (Appendix A, Section A.4) |
| `labs/` | Each chapter's lab listings that aren't module code, as one runnable script per chapter, generated from the chapter. `ch13_sort_lab.py` is the script the chapter calls `sort_lab.py` |
| `demos/` | Each chapter's script listings outside the lab section, as one runnable script per chapter, generated from the chapter. All of Chapter 16's scripts are in its lab, so it has no demo |
| `diagrams/` | The book's 18 diagrams as SVG files, one per figure (`chNN/figNN_MM.svg` is Figure N.M). They're part of the book, not the code: see License below |
| `CHECKSUMS.txt` | The SHA-256 hash of every file in `tinyml/` |
| `ERRATA.md` | Corrections to the book and the code |

**Download it and use it.** `tinyml/` here is the finished library, so you don't need to type any module. The labs teach by having you read each module beside its listings, run the tests, break things on purpose to see what fails, and extend the code (Appendix A, Section A.3). Typing is optional: the first task of each lab suggests one short piece to type yourself, and the tests check it. Keep an untouched copy, so that you can go back to it after you change a module.

## Quick start

You need **Python 3.10 or newer** (the book was tested on Python 3.14.6) and **NumPy** (tested with 2.5.2). Nothing needs a GPU, a network connection, or a dataset download.

No Git? On this page, choose **Code**, then **Download ZIP**, and unzip it. Otherwise, clone the repository:

```text
git clone https://github.com/coastalbreeze-ai/machine-learning-book.git
cd machine-learning-book
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install numpy
```

**Run the tests** from this folder:

```text
python -m unittest discover -s tests      # all 213 tests
python -m unittest tests.test_ch05        # one chapter's tests
```

**Run a lab script** from this folder or from `labs/`:

```text
python labs/ch03_leakage_lab.py
```

**Run a chapter's demonstrations** from this folder; they print the output shown in the book, most in a few seconds:

```text
python demos/ch09_demo.py
```

Each lab and demo script puts this folder on Python's path itself, so `tinyml` imports either way. Your own scripts should live in this folder, next to `tinyml`, or set `PYTHONPATH` to it (Appendix A, Section A.5).

Printed numbers should match the book exactly, except fit and prediction times and, on a different machine or BLAS library, the last digits of a few ill-conditioned results and the model hash in Chapter 15 (Appendix A, Section A.6).

To check that your copy of the library is unchanged, run `sha256sum -c CHECKSUMS.txt` (macOS: `shasum -a 256 -c CHECKSUMS.txt`). The repository's `.gitattributes` stops Git from converting line endings, which would change the hashes.

## What's not here

The solutions manual, the graded labs and their reference solutions, exam materials, slides, and other instructor materials are not in this repository. Instructors can request them by email at [instructors@coastalbreeze.ai](mailto:instructors@coastalbreeze.ai).

## License

The code in this repository is released under the [MIT License](LICENSE), copyright 2026 Kevin A. Lee. The book's text is not covered by that license; it remains under the book's copyright, all rights reserved. The diagrams in `diagrams/` are part of the book too: they are copyright 2026 Kevin A. Lee, all rights reserved, and not covered by the MIT License.
