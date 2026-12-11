"""LLM reward translator: natural-language instruction -> L2R-style reward calls -> psi.

``parse``     extracts the reward calls from the LLM's reply (``ast``, a whitelist, literal arguments only).
``tasks``     per-task API (the functions the LLM may call), the mapping to psi and the value's support.
``prompts``   the prompt templates (``direct``: one stage; ``l2r``: motion description, then reward code).
``client``    the Anthropic API call (optional dependency: ``pip install -e .[llm]``).
``translate`` one instruction through a template, the validator and one retry.
"""
