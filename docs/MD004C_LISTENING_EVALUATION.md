# MD-004C listening evaluation

No ratings were collected. Listener count is 0. Every score cell in `reports/md004c_listening_scores.csv` is empty. STOI is not used as intelligibility.

## Protocol

Each trial is two files, X and Y. Seed 20261203 assigns which file is the original and which is the 80 ms streamed reconstruction. The score sheet has only the blind id. The assignment is in `reports/md004c_listening_key.json`.

A listener would mark, for the reconstruction once it is identified from the key:

| Column | Meaning |
| --- | --- |
| intelligibility | Words can be repeated without a systematic miss |
| naturalness | The voice sounds like speech, not a coded buzz |
| distortion | Noise, warble, or roughness |
| missing_or_altered | Speech dropped or replaced |
| overall_preference | X or Y |

Listeners need to use the language of the item. Hindi and English are separate. This sheet was not sat.

## Material

12 pairs from the FLEURS validation split. The test split was not read. Originals were copied, not edited. Conditions are acoustic proxies, not a person's judgment of pace: quiet is the lowest RMS quartile, normal is the middle RMS quartile, fast is the highest energy-onset rate. Two disjoint clips per language per condition.

The MD-003 bar is at least 20 listeners and at least 30 pairs per language. This sheet is 12 pairs and zero listeners. It does not meet that bar.
