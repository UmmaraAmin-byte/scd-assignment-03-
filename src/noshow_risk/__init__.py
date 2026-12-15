"""No-show risk module for the OpenEMR appointment workflow (CSE325 Assignment 3).

Layers (each in its own package):
    ai/          AI component behind the RiskScorer interface (replaceable)
    rules/       deterministic business rules, points rule and action policy
    validation/  input validation before the AI and output validation after it
    features/    feature builder shared by online scoring
    data/        data access (SQLite simulation of the OpenEMR tables)
    service/     orchestration: scoring with timeout, fallback and logging
    web/         Flask screens from Assignment 2
"""

__version__ = "1.0.0"
