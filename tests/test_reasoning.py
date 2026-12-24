import heapq
import unittest

import torch

from hjepa_lab.reasoning.activation import (
    ActivationMemory,
    AttentionController,
    Event,
    EventQueue,
    fourier_features,
)
from hjepa_lab.reasoning.workspace import ReasoningWorkspace


class TestReasoning(unittest.TestCase):
    def test_event_queue_priority(self):
        q = EventQueue()
        q.push(Event(type="obs", priority=0.1))
        q.push(Event(type="instruction", priority=1.0))
        q.push(Event(type="danger", priority=0.8))
        self.assertEqual(q.pop().type, "instruction")
        self.assertEqual(q.pop().type, "danger")
        self.assertEqual(q.pop().type, "obs")

    def test_activation_memory_and_attention(self):
        m = ActivationMemory(key_dim=32, decay_rate=0.1)
        a = fourier_features(torch.tensor([0.2, 0.8]))
        b = fourier_features(torch.tensor([0.8, 0.2]))
        m.add(a, value=torch.ones(4), source="goal", timestamp=0.0)
        m.add(b, value=torch.zeros(4), source="goal", timestamp=0.0)
        m.decay(5.0)
        ctrl = AttentionController()
        probs = ctrl.probabilities(m, a, now=5.0)
        self.assertEqual(probs.shape, (2,))
        self.assertGreater(float(probs[0]), float(probs[1]))

    def test_workspace_interrupt_resume(self):
        m = ActivationMemory(key_dim=32)
        keys = [fourier_features(torch.tensor([0.2, 0.2])), fourier_features(torch.tensor([0.8, 0.8]))]
        for i, k in enumerate(keys):
            m.add(k, value=torch.full((4,), float(i)), source="goal", timestamp=0.0)
        ctrl = AttentionController()
        ws = ReasoningWorkspace(
            memory=m,
            attention=ctrl,
            verifier=lambda value, target: 1.0 if torch.argmax(value).item() == 0 else 0.0,
            min_steps=2,
            max_steps=4,
            threshold=0.9,
        )
        ev_a = Event(type="instruction", key=keys[0], payload={"target": torch.tensor([0.2, 0.2])}, priority=1.0)
        ev_b = Event(type="instruction", key=keys[1], payload={"target": torch.tensor([0.8, 0.8])}, priority=1.2)
        ws.handle_event(ev_a, now=0.0)
        self.assertTrue(ws.is_thinking())
        ws.step(now=0.1)
        ws.handle_event(ev_b, now=0.2)
        self.assertEqual(len(ws.checkpoints), 1)
        for _ in range(4):
            if ws.step(now=0.3) is not None:
                break
        self.assertEqual(ws.last_commit["index"], 1)
        self.assertTrue(ws.resume(now=1.0))
        for _ in range(4):
            if ws.step(now=1.1) is not None:
                break
        self.assertEqual(ws.last_commit["index"], 0)


if __name__ == "__main__":
    unittest.main()
