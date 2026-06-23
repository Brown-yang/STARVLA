import unittest
from unittest import mock

import numpy as np

from examples.LIBERO.eval_files import model2libero_interface as interface


class _FakeWebsocketClient:
    def __init__(self, *args, **kwargs):
        self.requests = []

    def get_server_metadata(self):
        return {"action_chunk_size": 8, "stage_history_length": 2}

    def predict_action(self, request):
        self.requests.append(request)
        return {"data": {"actions": np.zeros((1, 8, 7), dtype=np.float32)}}


class StageClientHistoryTest(unittest.TestCase):
    def test_client_sends_bounded_past_observation_history(self):
        with mock.patch.object(interface, "WebsocketClientPolicy", _FakeWebsocketClient):
            client = interface.ModelClient(action_ensemble=False)

        def example(value):
            return {
                "image": [np.full((224, 224, 3), value, dtype=np.uint8)],
                "lang": "pick the object",
            }

        first_output = client.step(example(1), step=0)
        client.step(example(2), step=1)
        refreshed_output = client.step(example(3), step=8)

        self.assertEqual(len(client.client.requests), 2)
        request_example = client.client.requests[-1]["examples"][0]
        history = request_example["stage_history_image"]
        self.assertEqual(len(history), 2)
        self.assertEqual(int(np.asarray(history[0][0]).mean()), 1)
        self.assertEqual(int(np.asarray(history[1][0]).mean()), 2)
        self.assertTrue(first_output["inference_refreshed"])
        self.assertTrue(refreshed_output["inference_refreshed"])
        self.assertIsNotNone(refreshed_output["inference_latency_ms"])


if __name__ == "__main__":
    unittest.main()
