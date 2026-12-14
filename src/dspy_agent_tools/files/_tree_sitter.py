"""Parser access shared by the file tools.

tree-sitter-language-pack 2.0 removed ``get_parser`` and only exports
``get_language``, which returns a ``tree_sitter.Language`` in both 1.x and
2.x. Build the ``Parser`` here instead of importing the removed helper.
"""

from tree_sitter import Parser
from tree_sitter_language_pack import get_language


def get_parser(language: str) -> Parser:
    """Return a tree-sitter parser for a language-pack language name."""
    return Parser(get_language(language))
