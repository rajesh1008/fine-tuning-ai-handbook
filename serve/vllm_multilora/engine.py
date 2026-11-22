"""Generate with a named adapter on the paged teaching engine."""
from serve.scratch_server.engine import ScratchEngine, generate_kv


class MultiLoRAEngine:
    def __init__(self, bank, block_size=16, n_blocks=512):
        self.bank = bank
        self.eng = ScratchEngine(bank.model, bank.tok, block_size=block_size, n_blocks=n_blocks)
        self.last_switch_s = 0.0

    def generate(self, adapter, input_ids, max_new=72):
        self.last_switch_s = self.bank.set_adapter(adapter)
        return generate_kv(self.eng, input_ids, max_new=max_new)

    def switch(self, adapter):
        self.last_switch_s = self.bank.set_adapter(adapter)
        return self.last_switch_s
