# MD-015 withdrawal and checkpoint policy

This is a decision framework. It is not a promise. Machine unlearning has not been demonstrated for Candidate C. This package does not promise that a checkpoint can be kept after withdrawal, and it does not promise that a checkpoint can be purged of one person.

No participant exists. No checkpoint has been trained on participant audio. The rows below are the choices a reviewer has to make before any recording.

| Stage | Original audio | Derived audio | Transcript | Annotations | Teacher targets | Remove from the training set | Checkpoint | Retrain | Unlearning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Before processing | Delete. Nothing else exists. | None | None | None | None | Not yet included | None | Not applicable | Not applicable |
| B. After preprocessing | [DECISION REQUIRED] | [DECISION REQUIRED] | None yet | None yet | None yet | If a row was created, remove it | None | Not applicable | Not applicable |
| C. After annotation | [DECISION REQUIRED] | [DECISION REQUIRED] | [DECISION REQUIRED] | [DECISION REQUIRED] | None yet | Remove the row | None | Not applicable | Not applicable |
| D. After EnCodec or teacher targets exist | [DECISION REQUIRED] | [DECISION REQUIRED] | [DECISION REQUIRED] | [DECISION REQUIRED] | Delete the cached targets unless the reviewer writes a different rule | Remove the row | None yet | Not applicable | Not demonstrated |
| E. After a checkpoint has used the data | [DECISION REQUIRED] | [DECISION REQUIRED] | [DECISION REQUIRED] | [DECISION REQUIRED] | [DECISION REQUIRED] | Remove the row from any later set | [DECISION REQUIRED: delete, quarantine, or retain] | A full retrain without that person is the only reversal this project can describe today | Not demonstrated. Do not offer it as a remedy. |
| F. After a commercial model is distributed | Same open choices as E, plus copies already shipped | Same | Same | Same | Same | Future training sets | A shipped copy is outside the training machine. Retrieval of every copy is [DECISION REQUIRED] and may be impossible. | A new build without that person does not erase distributed copies | Not demonstrated |

Limits that stay true regardless of the choice: deleting a wav does not by itself change weights that were already updated from it. A retained checkpoint can still reflect that audio. An unlearning method is not available here until someone measures it on Candidate C and a reviewer accepts the measurement. Teacher Mimi ids are not a withdrawal tool and are not EnCodec ids.

The organization and the legal reviewer own this choice. This package does not pick delete, quarantine, or retain for stages E and F.
