import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest


class CPUGenerationOrchestrator(unittest.TestCase):
    def test_only_module_local_trainer_device_changes(self):
        path=Path(__file__).parents[1]/'scripts/smoke_joint_rfd4_cpu_generation.py'
        spec=importlib.util.spec_from_file_location('cpu_generation_smoke',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        seed=lambda value:value
        factory=lambda **kwargs:kwargs
        original=SimpleNamespace(seed_everything=seed,Trainer=factory);receipt={}
        proxy=module.cpu_lightning_proxy(original,receipt)
        kwargs={'accelerator':'gpu','devices':1,'num_nodes':1,'precision':'32-true','callbacks':['native_callback']}
        actual=proxy.Trainer(**kwargs)
        self.assertEqual(actual,{**kwargs,'accelerator':'cpu'})
        self.assertEqual(kwargs['accelerator'],'gpu')
        self.assertIs(original.Trainer,factory);self.assertIs(proxy.seed_everything,seed)
        self.assertEqual(receipt['trainer_override']['actual_accelerator'],'cpu')
        for change in [{'accelerator':'cpu'},{'devices':2},{'num_nodes':2},{'precision':'bf16-mixed'}]:
            with self.subTest(change=change),self.assertRaises(ValueError):proxy.Trainer(**{**kwargs,**change})
        with self.assertRaises(ValueError):proxy.Trainer('positional',**kwargs)
