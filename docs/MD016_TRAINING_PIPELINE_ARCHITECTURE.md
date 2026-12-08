# MD-016 training pipeline architecture

The pipeline is prepared. Candidate C was not trained. The authorization gate returns `DENY`.

The MD-016 brief lists configuration hash `f42d1fda449a2da990a27c5a510c6951f30e0b56ebdc17561a35142047e34220`. The file `configs/candidate_c_training.yaml` stores `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`, the same value recorded from MD-012 through MD-015. Those two strings differ by a transposition. The yaml was not edited.

| Piece | Where it lives | This milestone |
| --- | --- | --- |
| Candidate C shape | `microduplex/md011_experimental.py`, `configs/candidate_c_training.yaml` | Untouched |
| Sequence forward | `microduplex/train_forward.py` | Untouched. It already runs on Candidate C |
| Eight-book loss, activity, turn | `microduplex/joint_loss.py` | Untouched. Distillation weight stays 0 |
| d1 checkpoint format | `microduplex/checkpoint_io.py` | Untouched |
| Candidate C baseline checkpoint | `microduplex/candidate_c_checkpoint.py` | Untouched. Still refuses a trained label |
| Frozen EnCodec | checkpoint and `encodec_stream.py` | Read only |
| MD-015 gates | `docs/MD015_TRAINING_AUTHORIZATION_GATES.md` | Not marked passed |
| Real-data loader | `microduplex/training_dataset.py` `load_for_training` | Denies unless the gate is ALLOW, which it is not |
| Synthetic fixtures | `training_dataset.py`, `training_audio.py`, `training_batch.py` | New. Provenance `md016-synthetic-fixture` |
| Optional overlap, interruption, backchannel terms | `training_loss.py` | New. Weights are 0, so a missing label adds nothing |
| Optimizer step | `training_engine.py` | New. Refuses `ExperimentalDialogue` and `DialogueD1`. Steps a disposable linear probe only |
| Synthetic checkpoint | `training_checkpoint.py` | New. `trained` is false. Production names are refused |
| Scores | `training_eval.py` | Conversational metrics stay unscored |

Frozen d1, the EnCodec checkpoint, and the adapter hashes were the same before and after this work.
