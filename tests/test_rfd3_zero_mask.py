"""Numerical guards against the exact pinned native class, without heavy imports."""
import ast
from functools import partial
import math
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch=None

from retro_gan.models.rfd3_zero_mask import _forward,BLOCKS_SHA256
from retro_gan.models.joint_diffusion import file_sha

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/tools/foundry-1acc43ad/models/rfd3na/src/rfd3na/model/layers/blocks.py'


@unittest.skipUnless(torch is not None and SOURCE.exists(),'Optional Torch and pinned native checkout required')
class ZeroMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert file_sha(SOURCE)==BLOCKS_SHA256
        # Compile only the unmodified class AST from the pinned implementation;
        # no copied mathematical reimplementation can make both paths agree.
        node=next(n for n in ast.parse(SOURCE.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='SinusoidalDistEmbed')
        scope={'torch':torch,'nn':torch.nn,'math':math,'linearNoBias':partial(torch.nn.Linear,bias=False)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(SOURCE),'exec'),scope)
        cls.native=scope['SinusoidalDistEmbed']

    def setUp(self):
        torch.manual_seed(17)
        self.model=self.native(c_atompair=16).eval()
        self.pos=torch.zeros(5,3);self.mask=torch.zeros(5,5,1,dtype=torch.bool)

    def compare(self,pos=None,mask=None,fast=True):
        pos=self.pos if pos is None else pos;mask=self.mask if mask is None else mask
        stats={'fast_calls':0,'fallback_calls':0,'fallback_reasons':{},'output_dtypes':[],'output_shapes':[]}
        original=self.model.forward;called=[]
        def observed(p,m):called.append((tuple(p.shape),tuple(m.shape)));return original(p,m)
        expected=original(pos,mask);actual=_forward(self.model,observed,pos,mask,stats)
        self.assertEqual(actual.dtype,expected.dtype)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
        self.assertEqual(stats['fast_calls'],int(fast));self.assertEqual(stats['fallback_calls'],int(not fast))
        self.assertEqual(called,[((1,3),(1,1,1))] if fast else [(tuple(pos.shape),tuple(mask.shape))])
        return actual,stats

    def test_exact_native_fp32_and_bf16_output_dtype(self):
        for batch in (False,True):
            for autocast in (False,True):
                for dtype in (torch.float32,torch.bfloat16):
                    with self.subTest(batch=batch,autocast=autocast,input_dtype=dtype),torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16,enabled=autocast):
                        pos=self.pos.to(dtype)
                        if batch:pos=pos.unsqueeze(0).expand(2,-1,-1)
                        mask=self.mask.unsqueeze(0).expand(2,-1,-1,-1) if batch else self.mask
                        output,_=self.compare(pos,mask)
                        self.assertEqual(output.dtype,torch.bfloat16 if autocast else torch.float32)
                        self.assertTrue(output.is_contiguous())

    def test_mixed_mask_and_unsupported_promotion_fall_back(self):
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
            mask=self.mask.clone();mask[1,2]=True
            self.compare(mask=mask,fast=False)
            output,stats=self.compare(mask=self.mask.float(),fast=False)
            self.assertEqual(output.dtype,torch.float32)
            self.assertIn('unsupported_input_dtype',stats['fallback_reasons'])

    def test_nonfinite_nonzero_and_unbounded_inputs_preserve_native_path(self):
        with torch.no_grad():
            for dtype in (torch.float32,torch.bfloat16):
                for value in (1.,float('nan'),float('inf')):
                    with self.subTest(position=value,input_dtype=dtype):
                        pos=self.pos.to(dtype).clone();pos[0,0]=value;self.compare(pos=pos,fast=False)
            for value in (float('nan'),float('inf'),1e30):
                with self.subTest(weight=value):
                    self.model.output_proj.weight.fill_(value);self.compare(fast=False)

    def test_training_and_gradient_tracking_keep_original_graph(self):
        self.model.train()
        with torch.no_grad():self.compare(fast=False)
        self.model.eval()
        output,_=self.compare(fast=False)
        self.assertIsNotNone(output.grad_fn);output.sum().backward()
        self.assertIsNotNone(self.model.output_proj.weight.grad)
        with torch.no_grad():self.compare(pos=self.pos.clone().requires_grad_(),fast=False)


if __name__=='__main__':unittest.main()
