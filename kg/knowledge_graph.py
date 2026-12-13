"""NetworkX knowledge graph with multilingual label index and relatedness.

Provides what the KG-assisted spell checker needs:
* `lookup(surface)`          exact (case/accent-insensitive) label -> entities
* `link_mentions(words)`     longest-match entity linking over a token list
* `single_token_labels()`    labels usable as correction candidates
* `relatedness(e, context)`  graph proximity of an entity to the entities
                             already linked in the sentence, with the path
                             used as human-readable evidence
* perturbation helpers       remove/modify relations and aliases (Task B)
"""
import copy
import json
import os
import unicodedata

import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
KG_PATH = os.path.join(os.path.dirname(HERE), "data", "kg", "healthcare_kg.json")


def norm(s: str) -> str:
    """Lowercase + strip accents + unify apostrophes."""
    s = s.lower().replace("’", "'")
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


class KnowledgeGraph:
    def __init__(self, data: dict):
        self.data = copy.deepcopy(data)
        self.g = nx.MultiDiGraph()
        for n in self.data["nodes"]:
            self.g.add_node(n["id"], type=n["type"], labels=n["labels"], aliases=n["aliases"])
        for e in self.data["edges"]:
            self.g.add_edge(e["source"], e["target"], key=e["relation"], relation=e["relation"])
        self._index()

    # ------------------------------------------------------------------
    def _index(self):
        self.label_index = {}        # normalised label (tuple of words) -> {(entity, lang, label)}
        for nid, attrs in self.g.nodes(data=True):
            entries = [(lab, lang) for lang, labs in attrs["labels"].items() for lab in labs]
            entries += [(a, "alias") for a in attrs["aliases"]]
            for lab, lang in entries:
                key = tuple(norm(lab).split())
                self.label_index.setdefault(key, set()).add((nid, lang, lab))
        self.max_len = max(len(k) for k in self.label_index)
        self.undirected = nx.Graph(self.g.to_undirected())

    def lookup(self, surface: str):
        return self.label_index.get(tuple(norm(surface).split()), set())

    def is_label(self, surface: str) -> bool:
        return bool(self.lookup(surface))

    def single_token_labels(self):
        """[(label, entity, lang)] for one-word labels/aliases."""
        out = []
        for key, ents in self.label_index.items():
            if len(key) == 1:
                for nid, lang, lab in ents:
                    out.append((lab, nid, lang))
        return out

    def link_mentions(self, words, skip=None):
        """Greedy longest-match linking. `words` are surface strings.

        Returns [(start, end, entity_id, label)]; position `skip` is ignored
        (the word under correction must not serve as its own context).
        """
        nw = [norm(w) for w in words]
        out, i = [], 0
        while i < len(nw):
            hit = None
            for L in range(min(self.max_len, len(nw) - i), 0, -1):
                if skip is not None and i <= skip < i + L:
                    continue
                key = tuple(nw[i:i + L])
                if key in self.label_index:
                    hit = (L, key)
                    break
            if hit:
                L, key = hit
                for nid, lang, lab in sorted(self.label_index[key]):
                    out.append((i, i + L, nid, lab))
                i += L
            else:
                i += 1
        return out

    def _edge_rel(self, a, b):
        if self.g.has_edge(a, b):
            return f"{a} -{next(iter(self.g[a][b]))}-> {b}"
        return f"{b} -{next(iter(self.g[b][a]))}-> {a}"

    def relatedness(self, entity, context_entities, max_hops=2):
        """Score in [0, 1]: 1 for a direct relation, 0.5 for two hops, else 0.

        Returns (score, evidence) where evidence lists the relation paths.
        """
        best, evidence = 0.0, []
        if entity not in self.undirected:
            return 0.0, []
        for ce in set(context_entities):
            if ce == entity or ce not in self.undirected:
                continue
            try:
                path = nx.shortest_path(self.undirected, entity, ce)
            except nx.NetworkXNoPath:
                continue
            hops = len(path) - 1
            if hops > max_hops:
                continue
            score = 1.0 / hops
            ev = " ; ".join(self._edge_rel(path[k], path[k + 1]) for k in range(hops))
            if score > best:
                best, evidence = score, [ev]
            elif score == best:
                evidence.append(ev)
        return best, evidence

    def entity_type(self, nid):
        return self.g.nodes[nid]["type"]

    # ------------------------------------------------------------------
    # Perturbation helpers (return modified copies)
    # ------------------------------------------------------------------
    def without_edge(self, source, relation, target):
        d = copy.deepcopy(self.data)
        d["edges"] = [e for e in d["edges"]
                      if not (e["source"] == source and e["relation"] == relation and e["target"] == target)]
        return KnowledgeGraph(d)

    def with_edge(self, source, relation, target):
        d = copy.deepcopy(self.data)
        d["edges"].append({"source": source, "relation": relation, "target": target})
        return KnowledgeGraph(d)

    def without_label(self, entity, label):
        d = copy.deepcopy(self.data)
        for n in d["nodes"]:
            if n["id"] == entity:
                n["aliases"] = [a for a in n["aliases"] if a != label]
                n["labels"] = {lang: [x for x in labs if x != label] for lang, labs in n["labels"].items()}
        return KnowledgeGraph(d)

    def without_entity(self, entity):
        d = copy.deepcopy(self.data)
        d["nodes"] = [n for n in d["nodes"] if n["id"] != entity]
        d["edges"] = [e for e in d["edges"] if entity not in (e["source"], e["target"])]
        return KnowledgeGraph(d)

    # ------------------------------------------------------------------
    def summary(self):
        rels = {}
        for _, _, r in self.g.edges(data="relation"):
            rels[r] = rels.get(r, 0) + 1
        types = {}
        for _, t in self.g.nodes(data="type"):
            types[t] = types.get(t, 0) + 1
        multilingual = sum(1 for _, a in self.g.nodes(data=True) if a["labels"].get("es"))
        n_aliases = sum(len(a["aliases"]) for _, a in self.g.nodes(data=True))
        return {"stats": {"entities": self.g.number_of_nodes(), "relations": self.g.number_of_edges(),
                          "relation_types": rels, "entity_types": types,
                          "entities_with_spanish_labels": multilingual,
                          "aliases_abbreviations": n_aliases,
                          "indexed_surface_forms": len(self.label_index)},
                "nodes": self.data["nodes"], "edges": self.data["edges"]}

    def export_graphml(self, path):
        g = nx.MultiDiGraph()
        for nid, a in self.g.nodes(data=True):
            g.add_node(nid, type=a["type"], label_en="|".join(a["labels"].get("en", [])),
                       label_es="|".join(a["labels"].get("es", [])), aliases="|".join(a["aliases"]))
        for s, t, r in self.g.edges(data="relation"):
            g.add_edge(s, t, relation=r)
        nx.write_graphml(g, path)

    def draw(self, path, highlight=None, title="Healthcare knowledge graph (EN/ES)"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        colors = {"Drug": "#4299e1", "Disease": "#e53e3e", "Symptom": "#ed8936", "BodyPart": "#48bb78",
                  "Test": "#9f7aea", "DrugClass": "#a0aec0"}
        nodes = list(self.g.nodes) if highlight is None else list(highlight)
        sub = self.undirected.subgraph(nodes)
        if highlight is None:
            pos = nx.spring_layout(sub, seed=7, k=0.55, iterations=200)
        else:   # lay out each connected component in its own cell
            comps = sorted(nx.connected_components(sub), key=len, reverse=True)
            cols = 2 if len(comps) > 1 else 1
            pos = {}
            for k, comp in enumerate(comps):
                cpos = nx.spring_layout(sub.subgraph(comp), seed=3, k=1.2) if len(comp) > 2 else \
                    {n: (i * 0.8 - 0.4, 0) for i, n in enumerate(comp)}
                ox, oy = (k % cols) * 3.0, -(k // cols) * 3.0
                for n, (x, y) in cpos.items():
                    pos[n] = (x + ox, y + oy)
        fig, ax = plt.subplots(figsize=(18, 13) if highlight is None else (12, 8))
        nx.draw_networkx_edges(sub, pos, ax=ax, alpha=0.35, width=1.0)
        for t, c in colors.items():
            ns = [n for n in sub.nodes if self.g.nodes[n]["type"] == t]
            if ns:
                nx.draw_networkx_nodes(sub, pos, nodelist=ns, node_color=c,
                                       node_size=420 if highlight is None else 900, ax=ax, label=t)
        labels = {}
        for n in sub.nodes:
            a = self.g.nodes[n]
            es = a["labels"].get("es", [""])[0]
            en = a["labels"]["en"][0]
            alias = f" ({a['aliases'][0]})" if a["aliases"] and highlight is not None else ""
            labels[n] = en + alias + (f"\n[{es}]" if es and norm(es) != norm(en) else "")
        nx.draw_networkx_labels(sub, pos, labels, font_size=7, ax=ax)
        if highlight is not None:
            el = {(u, v): self._edge_rel(u, v).split(" -")[1].split("->")[0] for u, v in sub.edges}
            nx.draw_networkx_edge_labels(sub, pos, el, font_size=7, ax=ax)
        ax.legend(scatterpoints=1, loc="lower left", markerscale=0.4)
        ax.set_title(title)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)


_KG = None


def load_kg(path=KG_PATH) -> KnowledgeGraph:
    global _KG
    if _KG is None or path != KG_PATH:
        with open(path, encoding="utf-8") as fh:
            kg = KnowledgeGraph(json.load(fh))
        if path != KG_PATH:
            return kg
        _KG = kg
    return _KG
