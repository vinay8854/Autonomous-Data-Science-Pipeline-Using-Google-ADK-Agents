"""
schema.py
---------
Shared data types for the DS pipeline.
"""
class PipelineResult:
    """Structured container for full pipeline output."""
    def __init__(self):
        self.fingerprint:      dict = {}
        self.memory_matches:   list = []
        self.preprocessing:    dict = {}   # {clean_df, steps}
        self.eda:              dict = {}   # {stats, insights, figures}
        self.strategy:         dict = {}   # {source, task_type, models, ...}
        self.training:         dict = {}   # {winner, all_results, figures}
        self.memory_saved:     bool = False
        self.memory_key:       str  = ""
        self.errors:           list = []
        self.log:              list = []   # step-by-step log messages

    def add_log(self, msg: str):
        self.log.append(msg)
