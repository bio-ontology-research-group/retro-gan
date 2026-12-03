# Supplementary RF3 sequence-only input check

IBEX job **57027067** was submitted once for the five original joint RFD3 seed-17 pairs and five previously exposed observed-fragment pairs. The ledger retains all 45 frozen rows. The other 35 rows are outside this CPU job. All ten prepared payloads agreed with their source coordinates and differed from all 112 prior local binary inputs checked.

IBEX verified all 12 staged hashes before submission. The job requests eight CPUs, 32 GiB of memory and up to 20 minutes. Its initial scheduler state was pending for priority at 16:17:10 IBEX time on 3 December 2026. The job name was set to `retro-rf3-supp45-inputs` to make duplicate checks unambiguous. The job completed in 5 minutes 8 seconds with exit code 0. All ten cases passed the native sequence-only parser. Each pair retained both exact chains with no MSA, template or coordinate conditioning. The bundled checkpoint was verified without loading the model.

## CPU receipts and submitted predictions

The scheduler receipt is `0ed892a8914d2d1b046ade0ba63b5241781112e912185bcecf17fe3814b4c56e`. The native preparation receipt is `dd0acecd09e198caf4906b336bfa59bd1f905a89c8d74c5ebb13f371792fdd5d` and references ten prepared receipts and ten native input files. All twenty hashes, exact chain sequences and evaluator identities matched.

The GPU array uses the unchanged RF3 launcher and worker for those ten inputs, with 50 diffusion steps, ten recycles, one sample and seed 17. The array plan is `10a6526c4a0851362626599cf56bfc93e445e59688995778765ead0cf2e26653`, the dispatcher snapshot inventory is `fdd4060d13e3727824af3d3e9e2f84d1872594b0856878b9334f24c7d8c5ca27` and the GPU proposal is `ccbae92ad9c6f2b300010cd7ae58c732ac97dfa57a60f9d38b63505e4cba561d`. IBEX accepted array **57027950** at 16:27:29 IBEX time on 3 December 2026 after all four staged files and the pinned evaluator passed checksum verification. It queued ten tasks with one running at a time. Each task requests one A100, eight CPUs, 64 GiB of memory and at most 30 minutes. The approved node override selects `gpu101-16-l` without changing scientific settings. The first scheduler check reported pending for priority with no estimated start. Its receipt is `3a4c802b8139a700788c336617c618382de4c86c55949d7377a033db0668c5f8`. No assessment job was submitted. Generated-pair agreement measures scaffold self-consistency. The observed binary fragments provide a separate structural calibration.

## Frozen files and evaluator

- [Input builder](../../scripts/prepare_supplementary_rf3_inputs.py) `5daa828dab067054d47401c73ea120ced625d5adf16d57c0673248f2200dd4e0`
- Approved CPU proposal `bfeef2fbfa1a3d03627f954761754cc4eb808f12c7a195af8f534071bfcbe148`
- Staged manifest `0abf71165d6a29a717dc523ca32229e3740fa7ccf60f414d43823147978fc116`
- Staged 45-row ledger `5bc43aeecde57942d3234f8ede51a9bd5af4ed525c38cb0c04ab5949f2dcff24`
- Frozen generation plan `766989f49b75a29699a956ad635a2e2b4607da2c25b323b53dcd30e6f16c2259`
- [Fragment protocol](../../configs/joint_codesign/experimental_fragments_v1.json) `83ffd284541e4ae462e0cdeb3da661c597d400f91bfb1f3aff8413a8c81a5304`
- Frozen observed-fragment manifest `76340909a3ec5a41bc44b31eb5e66167399449f85270ca87b8736cdafc5ea3aa`
- Frozen original transfer-panel manifest `b1636a9b8a39410edd0e3b049c2096952321753f5985b29e62c52466d63a5fdd`
- Verified CPU launcher snapshot inventory `b6b647ca81444aad1a4457efd306030a7305fc206a14b8a87e528a98e2f3834f`
- [RF3 settings](../../configs/joint_codesign/rf3_evaluation_v1.json) `90d7d007ea22f30113774029e47639ed943ea2bc7aa8ff06592beab4fca6e32a`
- [RF3 worker](../../scripts/run_rf3_evaluator.py) `cec52ac476e7b08fd4338cc8c087bce33602a526090432cc362c141b2d96ed54`
- Pinned RF3 weights `364ef592fd8042a9cf4176d045015190f8322f961ccca38d891b20ca578d3bb0`

## Observed-fragment context SHA-256 hashes

The original assemblies retain the deposited context, including product DNA or other partners where present. The binary fragments contain the contiguous observed protein and processed or product-associated RNA segments. The CPU gate receives only the two sequences. These cases were previously exposed and do not establish unseen transfer, full-precursor recognition or autonomous binary binding.

```text
9E8Z Ec83_development
  Original assembly       a1d6254717691ce7bb94af8f3040d005b36fccf11378ac9badc6b0bd1cdbee06
  Original observed atoms 5dcaa670bf6860fa6ed3863cfd2a6d69116628108518dec0cfef5d1dcf8136fd
  Binary fragment PDB     7bf300cf821687fc1525b20dac901fd838915c1c2c469aed570c11d9dc911349
  Binary observed atoms   ea79af7a851945f543b3d15a9f10e290f84a91ec414c28f80237a40d8f89f2a9
  Binary residue mapping  e2e9cd5de829b7b7e6b05aad7a4346ea21972e1927f1f046c5592a8b2566d96f
9KJX Eco7_Ec78
  Original assembly       bca0a3a4c85a8d15ba4d6da93b07a12b07790cc11e452012a96379742464e9af
  Original observed atoms b311e5bda4cb6e9d350b52cd2db6be8970b5dc42893db2ceab8d2da956884bf3
  Binary fragment PDB     72e505024e326ba80b64af3be29effd5de334ef3fdda426d841ddf878fc6beb4
  Binary observed atoms   d20ecac3a2fd64eecba4dd37759f6bfd128900872fab28411dbbae7e42e302df
  Binary residue mapping  4d371682b5459f66812cdd52dec7e97681ef948d2392092e50c7db92bbf19eac
9N69 ATPase_associated_IA
  Original assembly       b9db57804dc8d461aab9de2cefa578ca1dcf931562ddcc99c859fe7fc62b8054
  Original observed atoms 0782b65321117048b730dc775b613004e5b286ce9726e333224d36cc870f3469
  Binary fragment PDB     b60856510a7a5a2d6316a66616952f683192f539908292265f1a60cee59c5551
  Binary observed atoms   39130b2c2aee540b3b52f041fd3e3c47d7d597ee434ec32ddad62825691afce7
  Binary residue mapping  c4890a09a03f5e3b16da5ca69055efd3e1f1e40264268af0ecd49b039efea64c
36HT Kva2_IX
  Original assembly       b97a5a11f02c957efe5c75f58f6fc06abb60b2a9afb873696b2b899c8752eef0
  Original observed atoms 4dcf4300af676056382dab4d3f7c9536cb16c158ab401e73d1d63f1c01cc220f
  Binary fragment PDB     661231de759704cb8cb0c3f20a244722c0a791c566ef9e57028fb721367d49cb
  Binary observed atoms   dfc5cf0f46fe204a3bb189d92025780682cdbeaedaf40d4350db9abf74010e69
  Binary residue mapping  e0923d2c4544df3c824c820910d20622de436bd98e2581351e95ff4336637f6e
9P4J Eco8
  Original assembly       9a830e2b9e944efca77bbe52b2259eeac0324efbdfa9a88046d08924b4a416ac
  Original observed atoms 9677b92b8b442518644ad3a1622e289b8ec70f0807c44f3a9299daed219792cc
  Binary fragment PDB     67ecf4614c197db13506bae988057898661db6ee2d3ac5d2141f8b3b08c98c67
  Binary observed atoms   28967240ab61bd545ec9b7834baa3df3fb8b565a469ce0d3f2bdd94c93eea1da
  Binary residue mapping  d38e45f197e7646cb5f2a47640f631610f6cf11505e2bc681292f8b4212cc9df
```

## Original RFD3 seed-17 source SHA-256 hashes

```text
Ec83_development
  Attempt        69a604c4806ab6130704714cc07442a417510e7105b3308a4e41c0afec77cce0
  Execution      efb3c48d537f4ff938b3eac6795e70375e45d4e758be51e04c248da9c6ac0531
  Structure      3f3400208f305921399d1404311a9bc2e82fbe483aee5918817bf9ee6941f1f1
Eco7_Ec78
  Attempt        d3371814416ffd963e7857d39e2839a4c5bef500f7a37276a0408de197685297
  Execution      5b612b13ae782a50eaba1c607721f927f66570b5cae314255050473b76b639c4
  Structure      cc79c64477a44191703856b51bfe1109bb93a163844c43691eda0f4111e7b016
ATPase_associated_IA
  Attempt        7f6a9d8ad2488bd6f33f66793ba0353aeaf0b04a19283824a7714d03fc38ba21
  Execution      6c1fb153718bf599be97f3296f8957a8fb4530e3e5ba065cbfdc82c198357187
  Structure      c87f84e2605104377c55b2e0028d44837543b05ff8c76b003629320f183efb69
Kva2_IX
  Attempt        dcf9b2f8ab8dde820da14fc40741c112ce997eaf7b5450ea791b96cfa18e06ee
  Execution      9bf12b6acf3fbe34efd8b6a393683558cfbfba8002ccefce1cd90a7e2597be48
  Structure      ad463914deef0c8288e29c0c70796554311112f7aa339b74767746efca40ff53
Eco8
  Attempt        4a378e714a5fa0dd20abf9bd470ec0b8b1d131f50f1e36efd3cd84dc6d1dd9c7
  Execution      49c926221aacb050e4fcc1a34eccdd800f324e09e07389cfbfc1022bc52382f7
  Structure      03b182c29bb6fdc89cca801c788a62fec562f445ae13e8fc6246fc313c30c874
```
