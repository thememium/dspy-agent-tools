"""Select tool metadata with DSPy BestOfN. The default uses scripted answers."""

import argparse
import json

import dspy
from dspy.utils.dummies import DummyLM

from dspy_agent_tools import Toolbox, tool
from dspy_agent_tools.eval import Case, ToolEval


class Describe(dspy.Signature):
    """Propose a one-line summary and short search aliases for this tool.
    Describe only its own capabilities. Avoid competing tools' names.
    """

    description: str = dspy.InputField()
    summary: str = dspy.OutputField()
    aliases: list[str] = dspy.OutputField()


def invoices(customer_id: str) -> list[str]:
    """Return a list of invoice IDs for a customer."""
    return [customer_id + "-001"]


def catalog(summary: str, aliases: list[str]) -> Toolbox:
    @tool(summary=summary, aliases=aliases, read_only=True)
    def shipment(order_id: str) -> str:
        """Return a shipment's current location by order ID."""
        return f"{order_id} is in transit"

    return Toolbox([invoices, shipment])


TRAIN = (
    Case("track parcel", ("shipment",)),
    Case("delivery progress", ("shipment",)),
    Case("customer invoices", ("invoices",)),
)
HELD_OUT = (
    Case("where is my package", ("shipment",)),
    Case("find invoice IDs", ("invoices",)),
)


def score(summary, aliases, cases):
    with catalog(summary, aliases) as tools:
        return ToolEval(tools, cases).discovery()["hit@1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        help="Opt in to a provider model with up to four candidate generations.",
    )
    args = parser.parse_args()
    baseline = "Return a shipment's current location by order ID."
    answers = [
        {"summary": baseline, "aliases": ["shipping"]},
        {
            "summary": "Locate an order in transit.",
            "aliases": ["track parcel", "delivery progress", "package"],
        },
    ]
    lm = dspy.LM(args.model) if args.model else DummyLM(answers)
    chooser = dspy.BestOfN(
        module=dspy.Predict(Describe),
        N=4 if args.model else len(answers),
        reward_fn=lambda inputs, pred: score(pred.summary, pred.aliases, TRAIN),
        threshold=1.0,
    )
    with dspy.context(lm=lm):
        best = chooser(description=baseline)
    print(
        json.dumps(
            {
                "summary": best.summary,
                "aliases": best.aliases,
                "held_out_before": score(baseline, [], HELD_OUT),
                "held_out_after": score(best.summary, best.aliases, HELD_OUT),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
