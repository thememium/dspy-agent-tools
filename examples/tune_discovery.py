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
    parser.add_argument(
        "--objective",
        choices=["discovery", "selection"],
        default="discovery",
        help="Rank proposals by offline retrieval or actual ReAct tool selection.",
    )
    args = parser.parse_args()
    if args.objective == "selection" and not args.model:
        parser.error(
            "--objective selection requires --model and makes repeated LM calls"
        )
    baseline = "Return a shipment's current location by order ID."
    answers = [
        {"summary": baseline, "aliases": ["shipping"]},
        {
            "summary": "Locate an order in transit.",
            "aliases": ["track parcel", "delivery progress", "package"],
        },
    ]
    lm = dspy.LM(args.model) if args.model else DummyLM(answers)
    judge = (
        dspy.LM(args.model, cache=False, temperature=0)
        if args.objective == "selection"
        else None
    )

    def reward(inputs, pred):
        if judge is None:
            return score(pred.summary, pred.aliases, TRAIN)
        with catalog(pred.summary, pred.aliases) as tools:
            return ToolEval(tools, TRAIN).compare(lm=judge)["spec"]["selection"]

    chooser = dspy.BestOfN(
        module=dspy.Predict(Describe),
        N=4 if args.model else len(answers),
        reward_fn=reward,
        threshold=1.0,
    )
    with dspy.context(lm=lm):
        best = chooser(description=baseline)
    output = {"summary": best.summary, "aliases": best.aliases}
    if judge is None:
        output.update(
            held_out_before=score(baseline, [], HELD_OUT),
            held_out_after=score(best.summary, best.aliases, HELD_OUT),
        )
    else:
        with catalog(best.summary, best.aliases) as tools:
            report = ToolEval(tools, HELD_OUT).compare(lm=judge)
        output.update(
            held_out_before=report["raw"]["selection"],
            held_out_after=report["spec"]["selection"],
            paired=report["paired"]["selection"],
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
