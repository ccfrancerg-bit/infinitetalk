import http.server
import importlib.util
import socketserver
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def charger(nom: str, fichier: Path):
    spec = importlib.util.spec_from_file_location(nom, fichier)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


generate = charger("generate_mod", ROOT / "scripts" / "generate.py")
worker = charger("worker_mod", ROOT / "scripts" / "worker.py")


class TestFenetres(unittest.TestCase):
    def test_81_plus_72k(self):
        # 25 i/s : 3,24 s = 81 images ; 3,3 s dépasse -> 153 images ; 10 s -> 297.
        self.assertEqual(generate.aligned_frames(1.0), 81)
        self.assertEqual(generate.aligned_frames(3.24), 81)
        self.assertEqual(generate.aligned_frames(3.3), 153)
        self.assertEqual(generate.aligned_frames(9.0), 225)
        self.assertEqual(generate.aligned_frames(10.0), 297)
        for sec in (0.1, 2.0, 3.25, 6.48, 15.8, 49.9):
            n = generate.aligned_frames(sec)
            self.assertGreaterEqual(n, 81)
            self.assertEqual((n - 81) % 72, 0)
            self.assertGreaterEqual(n / 25, sec)

    def test_memoire_rife_trois_fois_marge_1_6(self):
        attendu = 81 * 720 * 1280 * 3 * 4 * 3 * 1.6
        self.assertAlmostEqual(generate.rife_memory_required_bytes(81, 720, 1280), attendu)


class TestGraphe(unittest.TestCase):
    def _graphe(self, rife=False):
        return generate.build_graph(
            image_name="img.png",
            audio_name="audio.wav",
            width=720,
            height=1280,
            total_frames=153,
            seed=42,
            attention_mode="sageattn",
            blockswap=10,
            use_rife=rife,
            filename_prefix="test_prefix",
        )

    def test_reglages_fixes(self):
        g = self._graphe(False)
        s = g["sampler"]["inputs"]
        self.assertEqual(s["steps"], 4)
        self.assertEqual(s["scheduler"], "euler")
        self.assertEqual(s["shift"], 3.0)
        self.assertEqual(g["audio_embeds"]["inputs"]["audio_scale"], 1.0)
        self.assertEqual(g["audio_embeds"]["inputs"]["num_frames"], 153)
        self.assertEqual(g["i2v"]["inputs"]["colormatch"], "mkl")
        self.assertEqual(g["i2v"]["inputs"]["mode"], "infinitetalk")
        self.assertEqual(g["model"]["inputs"]["attention_mode"], "sageattn")
        self.assertEqual(g["blockswap"]["inputs"]["blocks_to_swap"], 10)
        self.assertEqual(g["text"]["inputs"]["positive_prompt"], generate.PROMPT_POSITIVE)
        self.assertNotIn("rife", g)
        self.assertEqual(g["video"]["inputs"]["frame_rate"], 25)
        self.assertEqual(g["video"]["inputs"]["images"], ["pass_images", 0])

    def test_rife_x2_et_jamais_compile(self):
        g = self._graphe(True)
        self.assertIn("rife", g)
        self.assertEqual(g["rife"]["inputs"]["multiplier"], 2)
        self.assertFalse(g["rife"]["inputs"]["torch_compile"])
        self.assertEqual(g["video"]["inputs"]["frame_rate"], 50)
        self.assertEqual(g["video"]["inputs"]["images"], ["rife", 0])
        texte = str(g).lower()
        self.assertNotIn("torchcompilesettings", texte)
        self.assertNotIn("sageattn_3", texte)


class _Handler(http.server.BaseHTTPRequestHandler):
    scenario = []
    calls = 0

    def do_PUT(self):
        cls = self.__class__
        idx = min(cls.calls, len(cls.scenario) - 1)
        code = cls.scenario[idx] if cls.scenario else 200
        cls.calls += 1
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length:
            self.rfile.read(length)
        self.send_response(code)
        self.end_headers()

    def log_message(self, *args):
        return


class TestUploadRetry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(delete=False)
        self.tmp.write(b"fake-mp4")
        self.tmp.close()
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/upload"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        Path(self.tmp.name).unlink(missing_ok=True)

    def _reset(self, scenario):
        _Handler.scenario = scenario
        _Handler.calls = 0

    def test_rejoue_500_429_puis_200(self):
        self._reset([500, 429, 200])
        n = worker.upload_mp4_curl(self.url, Path(self.tmp.name), base_sleep=0.01)
        self.assertEqual(n, 3)
        self.assertEqual(_Handler.calls, 3)

    def test_refus_net_403_sans_rejeu(self):
        self._reset([403])
        with self.assertRaises(worker.UploadRefusedError):
            worker.upload_mp4_curl(self.url, Path(self.tmp.name), base_sleep=0.01)
        self.assertEqual(_Handler.calls, 1)

    def test_quatre_essais_max_puis_erreur(self):
        self._reset([503])
        with self.assertRaises(worker.UploadError):
            worker.upload_mp4_curl(self.url, Path(self.tmp.name), base_sleep=0.01)
        self.assertEqual(_Handler.calls, 4)

    def test_408_rejoue(self):
        self._reset([408, 200])
        n = worker.upload_mp4_curl(self.url, Path(self.tmp.name), base_sleep=0.01)
        self.assertEqual(n, 2)


if __name__ == "__main__":
    unittest.main()
