# MD-003B2 licence and provenance

Audio and text are separate records. This is a reading of the published documents, not a legal opinion.

## Audio

Repository: `google/fleurs`
Revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
Card: https://huggingface.co/datasets/google/fleurs/raw/main/README.md
API revision check: https://huggingface.co/api/datasets/google/fleurs

The card YAML says `license: cc-by-4.0`. The prose says the datasets are under Creative Commons CC-BY and does not print the version. The version used here is the YAML tag. Legal code: https://creativecommons.org/licenses/by/4.0/legalcode

CC BY 4.0 section 2 grants reproduction, sharing, and adapted material for the licensed work. Section 3 requires attribution when that material is shared. The licence text does not contain a separate machine-learning clause. Format conversion and a later codec trained on the recordings stay under that grant, with the attribution below kept with the manifest. The card's task label is automatic speech recognition. No extra training prohibition was found on the card.

Attribution: Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna, FLEURS, arXiv:2205.12446, https://arxiv.org/abs/2205.12446, plus the Hugging Face dataset `google/fleurs` at the revision above.

## Text

The recordings read FLoRes dev and devtest sentences. FLORES-200 is published as CC-BY-SA 4.0 at https://github.com/facebookresearch/flores and https://huggingface.co/datasets/facebook/flores. The FLEURS CC-BY tag does not replace that text licence. No separate text review was done. Transcripts are not inputs to this codec protocol and were not copied into the manifests.

## What was fetched

Official `train`, `validation`, and `test` parquet files for `hi_in` and `en_us` only. Container SHA-256 values match the LFS ids at this revision. LibriSpeech, Common Voice, Human-1, Moshi, Kathbath, and Shrutilipi were not downloaded.
