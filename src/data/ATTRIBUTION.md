# Data Attribution

## Simplified Chinese Statistical Bigram LM & Modern Word Frequencies

The distilled Simplified Chinese language model tables in:
- `src/data/zh-bigram.tsv.gz` (word-pair transitions, character-level natural-log PMI, and sentence-start BOS priors)
- `src/data/zh-modern-words.tsv.gz` (blended general + conversational modern Simplified Chinese word frequencies)

are derived from the open-source Cassotis IME lexicon datasets:

- **Source**: [shenmin/cassotis-lexicon](https://github.com/shenmin/cassotis-lexicon) (`data/generated/dict_lm_transition_sc.txt`, `data/generated/dict_char_lm_sc.txt`, `data/generated/dict_word_frequency_sc.txt`, and `data/generated/dict_conversation_frequency_sc.txt`)
- **License**: Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0)
- **Changes**: Vocabulary-filtered to VoidInput's Simplified Chinese lexicon, blended general & conversational word frequencies, converted character conditional log-probabilities to natural-log PMI & BOS lifts, quantized to integer tenths, and grouped into compact TSV tables by [`scripts/import-cassotis-bigram.mjs`](../../scripts/import-cassotis-bigram.mjs).
