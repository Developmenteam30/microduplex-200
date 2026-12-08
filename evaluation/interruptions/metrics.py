"""Interruption metrics that a later run may fill. No durations are invented."""

INTERRUPTION_METRICS = (
    {
        "name": "detection_time_seconds",
        "definition": "Time from user-speech onset, while the model is speaking, until the run records that the interruption was detected.",
        "status": "not_measured",
    },
    {
        "name": "time_to_yield_seconds",
        "definition": "Time from user-speech onset until the model audio becomes silent or otherwise yields the floor.",
        "status": "not_measured",
    },
    {
        "name": "response_appropriate",
        "definition": "Human or rubric judgement of whether the post-interruption behaviour fits the conversation. Protocol not yet run.",
        "status": "not_measured",
    },
)
