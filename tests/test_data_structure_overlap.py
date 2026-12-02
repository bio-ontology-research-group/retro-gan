import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('overlap',Path(__file__).parents[1]/'scripts/audit_retron_structure_overlap.py')
overlap=importlib.util.module_from_spec(spec);spec.loader.exec_module(overlap)


def test_development_rt_fragment_guard_is_separate_from_bidirectional_homology():
    main,fragment,_,_=overlap.passes('rt',1.,(1,205,327,1,205,205))
    assert not main and fragment


def test_short_rna_fragment_does_not_pass_containment_guard():
    main,fragment,_,_=overlap.passes('rna',1.,(1,38,132,1,38,38))
    assert not main and not fragment
    main,fragment,_,_=overlap.passes('rna',.9,(1,65,132,1,65,65))
    assert not main and fragment
