"""Deterministic dialogue-graph extraction and serialization for the DTE context.

The graph for turn i is built only from the canonical text of turns < i, one message at a time and append-only.
Facts extracted from a message never depend on other messages, so the encoder and the decoder build the same graph
whenever the earlier turns were recovered exactly.
"""
import re
from dataclasses import dataclass, field

from spacy.lang.en.stop_words import STOP_WORDS

from dailydialog import speaker

# Chat fillers that STOP_WORDS misses; they carry no topic.
FILLERS = {"okay", "yeah", "yes", "oh", "thank", "thanks", "sure", "please", "hello", "hi", "sorry", "right", "good",
           "great", "really", "like", "know", "think", "want", "need", "got", "get", "let", "going", "mean", "well",
           "lot", "fine", "nice", "time", "way", "thing", "things"}
SKIP = STOP_WORDS | FILLERS
WEEKDAYS_MONTHS = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "January", "February",
                   "March", "April", "June", "July", "August", "September", "October", "November", "December"}


@dataclass
class Facts:
    entities: list = field(default_factory=list)
    topics: list = field(default_factory=list)
    relations: list = field(default_factory=list)  # (subject, verb, object); subject may be SELF or OTHER

    def to_dict(self):
        return {"entities": self.entities, "topics": self.topics, "relations": [list(r) for r in self.relations]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["entities"], d["topics"], [tuple(r) for r in d["relations"]])


SELF, OTHER = "<self>", "<other>"  # resolved to the actual speaker in DialogueGraph.update


def _unique(xs):
    return list(dict.fromkeys(xs))


_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_SENT_START = re.compile(r"(?:^|[.!?]\s+)[\"']?([A-Z])")
_CAP_SPAN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,}s?\b")
NOT_ACRONYMS = {"OK", "TV", "AM", "PM"}


class RuleExtractor:
    """Baseline: capitalized spans as entities, non-stopword words as topics, no relations."""
    name = "rule"

    def __call__(self, text):
        return self.pipe([text])[0]

    def pipe(self, texts):
        return [self._extract(t) for t in texts]

    def _extract(self, text):
        starts = {m.start(1) for m in _SENT_START.finditer(text)}
        ents = []
        for m in _CAP_SPAN.finditer(text):
            words = m.group().split()
            if m.start() in starts and words[0] not in WEEKDAYS_MONTHS:
                words = words[1:]  # sentence-initial capital is not evidence of a name
            if words and not (len(words) == 1 and len(words[0]) < 3):
                ents.append(" ".join(words))
        ents += [a for a in _ACRONYM.findall(text) if a not in NOT_ACRONYMS]
        ent_words = {w.lower() for e in ents for w in e.split()}
        topics = [w for w in (w.lower() for w in _WORD.findall(text))
                  if len(w) >= 3 and w not in SKIP and w not in ent_words and "'" not in w]
        return Facts(_unique(ents), _unique(topics), [])


class SpacyExtractor:
    """NER entities, noun lemmas as topics, (subject, verb, object) relations from the dependency parse."""
    name = "spacy"
    ENT_LABELS = {"PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
                  "DATE", "TIME", "MONEY"}
    OBJ_DEPS = {"dobj", "pobj", "attr", "dative", "oprd"}

    def __init__(self, model="en_core_web_sm", batch_size=256):
        import spacy
        self.nlp = spacy.load(model)
        self.batch_size = batch_size

    def __call__(self, text):
        return self._extract(self.nlp(text))

    def pipe(self, texts):
        return [self._extract(d) for d in self.nlp.pipe(texts, batch_size=self.batch_size)]

    def _extract(self, doc):
        ents = [_strip_det(e.text).rstrip(".,!?;:") for e in doc.ents if e.label_ in self.ENT_LABELS]
        ents = [e for e in ents if e]
        ent_words = {w.lower() for e in ents for w in e.split()}
        topics = [t.lemma_.lower() for t in doc
                  if t.pos_ in ("NOUN", "PROPN") and t.is_alpha and len(t) >= 3
                  and t.lemma_.lower() not in SKIP and t.lower_ not in ent_words]
        rels = []
        for chunk in doc.noun_chunks:
            root = chunk.root
            if root.dep_ not in self.OBJ_DEPS or root.pos_ == "PRON":
                continue
            head = verb_tok = root.head
            if head.pos_ == "ADP" and head.head.pos_ in ("VERB", "AUX"):
                verb_tok = head.head
                verb = f"{verb_tok.lemma_.lower()} {head.lemma_.lower()}"
            elif head.pos_ in ("VERB", "AUX"):
                verb = head.lemma_.lower()
            else:
                continue
            obj = _strip_det("".join(t.text_with_ws for t in chunk if t.pos_ not in ("DET", "PRON"))).rstrip(".,!?;:")
            if obj and verb_tok.lemma_ != "be":
                rels.append((_subject(verb_tok), verb, obj))
        return Facts(_unique(ents), _unique(topics), _unique(rels))


def _subject(verb):
    """Grammatical subject, climbing xcomp/conj chains ("you have to wait", "get off and catch")."""
    for _ in range(4):
        subj = next((c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")), None)
        if subj is not None:
            w = subj.lower_
            if w in ("i", "me", "we", "us"):
                return SELF
            if w == "you":
                return OTHER
            if subj.pos_ == "PRON":
                return w
            return _strip_det("".join(t.text_with_ws for t in subj.subtree
                                      if t is subj or t.dep_ in ("compound", "amod"))) or w
        if verb.dep_ in ("xcomp", "ccomp", "conj", "advcl") and verb.head is not verb:
            verb = verb.head
        else:
            break
    return OTHER if verb.tag_ == "VB" and verb.dep_ == "ROOT" else SELF  # bare root verb = imperative


def _strip_det(s):
    return re.sub(r"^(?:the|a|an|this|that|these|those|my|your|our|his|her|their)\s+", "", s.strip(), flags=re.I)


EXTRACTORS = {"rule": RuleExtractor, "spacy": SpacyExtractor}


class DialogueGraph:
    """Append-only graph over decoded turns. Recency is the last turn an item was mentioned."""

    def __init__(self):
        self.entities = {}   # name -> (speaker, turn)
        self.topics = {}     # lemma -> [count, last_turn]
        self.relations = {}  # (subject, verb, object) -> turn
        self.n_turns = 0

    def update(self, facts):
        t, spk, other = self.n_turns, speaker(self.n_turns), speaker(self.n_turns + 1)
        for e in facts.entities:
            self.entities.pop(e, None)
            self.entities[e] = (spk, t)
        for w in facts.topics:
            c = self.topics.get(w, [0, t])
            self.topics[w] = [c[0] + 1, t]
        for s, v, o in facts.relations:
            key = ({SELF: spk, OTHER: other}.get(s, s), v, o)
            self.relations.pop(key, None)
            self.relations[key] = t
        self.n_turns += 1
        return self

    def serialize(self, max_entities=None, max_topics=5):
        """Text block for the LM prompt; '' when empty. max_entities caps entities and relations (most recent)."""
        topics = sorted(self.topics.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))[:max_topics]
        rels = list(self.relations.items())
        ents = list(self.entities.items())
        if max_entities is not None:
            rels, ents = rels[-max_entities:], ents[-max_entities:]
        shown_objs = {o for (_, _, o), _ in rels}
        ents = [(e, v) for e, v in ents if e not in shown_objs]
        if not (topics or ents or rels):
            return ""
        lines = ["[DialogueGraph]"]
        if topics:
            lines.append("Topics: " + ", ".join(w for w, _ in topics))
        if ents:
            lines += ["Entities:"] + [f"- {e} | speaker={s} | turn={t + 1}" for e, (s, t) in ents]
        if rels:
            lines += ["Relations:"] + [f"- ({s}, {v}, {o})" for (s, v, o), _ in rels]
        lines.append("[/DialogueGraph]")
        return "\n".join(lines) + "\n"


def graphs_for_dialog(facts, **serialize_kw):
    """Serialized graph available when encoding each turn i (built from turns < i)."""
    g, out = DialogueGraph(), []
    for f in facts:
        out.append(g.serialize(**serialize_kw))
        g.update(f)
    return out
