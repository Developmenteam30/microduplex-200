# MD-003B1 attribution

## FLEURS

Dataset: google/fleurs
Revision: 70bb2e84b976b7e960aa89f1c648e09c59f894dd
Card: https://huggingface.co/datasets/google/fleurs
Raw card: https://huggingface.co/datasets/google/fleurs/raw/main/README.md

The card YAML says `license: cc-by-4.0`. The prose says: "All datasets are licensed under the Creative Commons license (CC-BY)." The prose does not print the version. The YAML tag is the version recorded here. Legal code: https://creativecommons.org/licenses/by/4.0/legalcode

Cite: Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna. FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. arXiv:2205.12446. https://arxiv.org/abs/2205.12446

The card says the recordings read 2009 n-way parallel sentences from the publicly available FLoRes dev and devtest sets, and that train speakers differ from dev and test speakers. This pilot did not download dev or test, so that speaker claim was not rechecked.

## Upstream text

FLoRes / FLORES-200 text is a separate work. The Facebook Research repository states FLORES-200 is CC-BY-SA 4.0: https://github.com/facebookresearch/flores. The Hugging Face card for `facebook/flores` says the same. The FLEURS CC-BY tag was not treated as covering that text. Share-alike on the sentences was not assumed to be waived. The transcripts were not republished as a new text corpus.

## LibriSpeech, not downloaded

OpenSLR SLR12 info file: https://www.openslr.org/resources/12/info.txt
Recorded licence line: `license: CC BY 4.0`
The same file lists `train-clean-100.tar.gz` as the 100-hour clean training set, and also lists LibriVox mp3 files and Project Gutenberg texts. Those archives were not downloaded. The corpus licence line was not treated as a new grant over those upstream materials.

## What this attribution does not say

No Hinglish result is claimed. These are single-speaker read sentences, so they are not evidence of full-duplex conversation. No participant consented to this audio.
