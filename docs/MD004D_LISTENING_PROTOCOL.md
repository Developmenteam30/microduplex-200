# MD-004D listening protocol

Listening is BLOCKED. No listener sat. `reports/md004d_listening_scores.csv` has empty rating cells. No score was filled in.

## Sheet

The score sheet columns are blind id, listener id, listener language, intelligibility, naturalness, distortion, missing or altered speech, and overall preference (X or Y).

The manifest, `reports/md004d_listening_manifest.csv`, is the experimenter key. It has the sample id, blind id, language, condition, role, path, file hash, and source hash. Listeners should not be shown that file.

## Material

Twelve pairs, Hindi and English, from the FLEURS validation split. The test split was not read. Original files were copied. Conditions are acoustic proxies: quiet is the low-RMS quartile, normal is the middle RMS quartile, fast is the high energy-onset rate. Two disjoint clips per language per condition. Order and X/Y assignment use seed 20261204. Reconstructions are the unchanged 80 ms stream.

## What a completed test would require

Listeners who use the language of the item. At least 20 listeners and at least 30 pairs per language, the MD-003 bar. This package is 12 pairs and zero listeners. STOI is not a substitute for these ratings.
