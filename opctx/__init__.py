"""opctx: where each gas-path signal reveals degradation, by operating context.

For every monitored signal of a turbofan engine, the package builds a readable
rule, in physical units, that says in which region of the operating context the
signal responds more strongly to degradation, and validates it on engines that
were not used to build it (``observability``). The rules feed readable and
black-box prognostic models (``prognosis``); ``obsstudy`` and ``robstudy`` run
the two phases of the study (development on training units, test on test
units) and ``reference`` fits the reference models.
"""

__version__ = "1.0.0"
