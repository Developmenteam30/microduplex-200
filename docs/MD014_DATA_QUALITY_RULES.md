# MD-014 data quality rules

The checker is `microduplex/md014_quality.py`. It does not modify the file it reads. No original FLEURS wav was opened by the audit script. Conversational files checked: 0. Conversational files passed: 0.

The checks are:

| Check | Failure |
| --- | --- |
| Duration | Missing or not positive |
| Empty file | Zero frames or zero-length file |
| Clipping | 16-bit peak at 32,767 |
| Silence | RMS below 20 on 16-bit samples |
| Channels | Fewer than two channels, or the two channels identical |
| Sample rate | Processed copy not 24,000 Hz |
| Corrupt | The WAV header or frames do not open |
| Duplicates | Same conversation id and recording id twice |
| Timestamps | End before start |
| Same-speaker overlap | One speaker's speech span starts inside their own previous span |
| Speakers | Fewer than two ids, or the same id on both sides |
| Language | Outside Hindi, English, Hinglish |
| Manifest | A required field absent |
| Provenance | Empty, or marked mixed or simulated |
| Consent | Placeholder id, or the repository consent file still unapproved |
| Splits | One speaker or one recording in more than one split |

Two different speakers may overlap. That is the overlap event, and the checker allows it. A report from these checks is a list of issue codes. It is not a licence decision and it does not create a consent id.
