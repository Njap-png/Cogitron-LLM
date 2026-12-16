# Cogitron Language Knowledge

A separate lexical corpus builder. It does not modify TinyStories, existing processed datasets, configs or checkpoints.

## Sources and licences

- Nonkid Open Data: 5,000 common words, plain definitions, parts of speech and examples. CC BY 4.0; retain the attribution: Data: Nonkid (https://nonkid.com), CC BY 4.0.
- Kaikki English Wiktionary: large Wiktionary-derived JSONL with senses, glosses, examples and relations. Wiktionary content is CC BY-SA 4.0 and GFDL where applicable. It is kept in a separate shard; review share-alike obligations before combining or distributing.
- Open English WordNet: semantic definitions, examples and semantic/lexical relations, CC BY 4.0. The builder downloads the official GWA WN-LMF XML and converts it into a separate JSONL shard.
- Datamuse API: thesaurus-style synonym relations. Underlying source licences may vary, so these results are stored separately and marked not training eligible.

## Run

Small initial build: python scripts/build_language_knowledge.py

Include the large Wiktionary-derived dump: python scripts/build_language_knowledge.py --include-kaikki

Bounded test of the large source: python scripts/build_language_knowledge.py --include-kaikki --kaikki-limit 10000

Add thesaurus relations: python scripts/build_language_knowledge.py --thesaurus --thesaurus-limit 500

Include Open English WordNet directly from its official GWA XML release: python scripts/build_language_knowledge.py --include-wordnet --wordnet-version 2025+

The builder maps the pinned `2025+` release name to the official `english-wordnet-2025-plus.xml.gz` download. The parser reads WN-LMF `Synset`, `LexicalEntry`, `Sense`, `Definition`, `Example`, `SynsetRelation` and `SenseRelation` elements. It keeps sense-level examples and antonyms, records synset/sense IDs, and avoids duplicate lemma rows within a synset. Completed source downloads are cached and reused on reruns. Downloads are written to a temporary `.part` file and only moved into the cache after a complete, non-empty transfer.

## Output

- data/language_knowledge/nonkid_cc_by_4.0.jsonl
- data/language_knowledge/wiktionary_cc_by_sa_4.0.jsonl (optional)
- data/language_knowledge/open_english_wordnet_cc_by_4.0.jsonl (optional)
- data/language_knowledge/thesaurus_relations_non_training.jsonl (optional)
- data/language_knowledge/data_manifest.json

Every definition record carries a stable ID, source URL, source name, licence, attribution, part of speech, definition, example and word relations. WordNet rows additionally retain their source synset and sense IDs. The builder filters non-English Kaikki entries and preserves source boundaries. Structural checks do not establish semantic correctness; human review and a held-out vocabulary benchmark are required before training.

## Training policy

Never concatenate dictionary rows into TinyStories. Review samples and licence compatibility, deduplicate lemma/sense pairs, create separate definition/usage/relation tasks and held-out splits, then compare vocabulary understanding and narrative quality against existing research checkpoints. Preserve all current checkpoints.
