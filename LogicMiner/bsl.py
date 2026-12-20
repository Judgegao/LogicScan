"""BSL syntax check for the format in SYSTEM_PROMPT Part 2 of describe.py: exactly one order(check [attribute, ...], action)."""
from lark import Lark, LarkError

BSL_PARSER = Lark(
    r"""
    spec: ordering
    ordering: "order" "(" "check" "[" attribute_list "]" "," IDENT ")"
    attribute_list: (IDENT ("," IDENT)*)?
    IDENT: /[a-z][a-z0-9_]*/
    %ignore /\s+/
    """,
    start="spec",
    parser="lalr",
)


def bsl_error(text):
    """Return None if text is valid BSL, otherwise a parser message for the repair prompt."""
    try:
        BSL_PARSER.parse(text)
        return None
    except LarkError as e:
        return str(e).strip()


def parse_bsl(text):
    """Return [(checks, action), ...] for valid BSL; raises LarkError otherwise."""
    return [
        ([str(t) for t in ordering.children[0].children], str(ordering.children[1]))
        for ordering in BSL_PARSER.parse(text).children
    ]


if __name__ == "__main__":
    assert parse_bsl("order(check [caller_is_owner, amount_gt_zero], set_parameter)") == (
        [(["caller_is_owner", "amount_gt_zero"], "set_parameter")])
    assert parse_bsl("order(check [], mint)") == [([], "mint")]
    for bad in ["order(check [CallerIsOwner], mint)", "order(check [a], )", "check [a] -> mint", "order(check [a], mint).",
                "order(check [], mint) order(check [a_is_b], burn)"]:
        assert bsl_error(bad) is not None, bad
    print("ok")
