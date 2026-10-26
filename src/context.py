"""Per-turn LM context for the ablation variants A1–A5 and baseline B2 (docs/experiment_design.md).

The prompt for turn i is a function of the text of turns < i only. The encoder and the decoder both feed decoded text to
DialogueState, so they build the same prompt whenever the earlier turns were recovered exactly. Each segment (header,
graph block, speaker tag, message) is tokenized separately, the same way fine-tuning must build its sequences.
"""
from dataclasses import dataclass

from dailydialog import HEADER, message_text, speaker_prefix
from graph import DialogueGraph


@dataclass(frozen=True)
class Variant:
    name: str
    window: object  # number of previous turns in the prompt, or None for the full history
    graph: str      # "none", "static" (built from turn 1, then frozen) or "live" (updated every turn)
    bare: bool = False  # no transcript at all: the prompt is the BOS token only (B2, as in Liu et al. 2025)


def variants(k=2):
    return {
        "A1": Variant("A1", 0, "none"),
        "A2": Variant("A2", k, "none"),
        "A3": Variant("A3", 0, "static"),
        "A4": Variant("A4", k, "live"),
        "A5": Variant("A5", None, "none"),
        "B2": Variant("B2", 0, "none", bare=True),
    }


class DialogueState:
    """Context state of one conversation, updated with each decoded turn."""

    def __init__(self, variant, tokenizer, extractor=None, max_entities=10, max_topics=5):
        if variant.graph != "none" and extractor is None:
            raise ValueError(f"{variant.name} needs a graph extractor")
        self.variant, self.tok, self.extractor = variant, tokenizer, extractor
        self.max_entities, self.max_topics = max_entities, max_topics
        self.texts = []
        self.graph = DialogueGraph()

    def append(self, text):
        g = self.variant.graph
        if g == "live" or (g == "static" and not self.texts):
            self.graph.update(self.extractor(text))
        self.texts.append(text)
        return self

    def segments(self):
        """Prompt for the next turn as text segments; the message itself is not included."""
        i, w = len(self.texts), self.variant.window
        segs = [HEADER]
        if self.variant.graph != "none":
            block = self.graph.serialize(max_entities=self.max_entities, max_topics=self.max_topics)
            if block:
                segs.append(block)
        for j in range(0 if w is None else max(0, i - w), i):
            segs += [speaker_prefix(j), message_text(self.texts[j])]
        segs.append(speaker_prefix(i))
        return segs

    def prompt_ids(self):
        if self.variant.bare:
            bos = self.tok.bos_token_id
            return [self.tok.eos_token_id if bos is None else bos]
        return [t for s in self.segments() for t in self.tok.encode(s)]
