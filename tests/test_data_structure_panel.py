from retro_gan.data.structure_panel import select_panel
import pytest


def row(pid, group, split='train', family='f', length=10):
    return {'pair_id':pid,'evaluation_group':group,'split':split,'rna_family':family,'rt_sequence':'A'*length,'rna_sequence':'A'*10}


def test_selection_is_deterministic_group_distinct_and_test_excluded():
    rows=[row('a','one'),row('b','one'),row('c','two'),row('d','three','validation'),row('e','four','test')]
    one,audit=select_panel(rows);two,_=select_panel(list(reversed(rows)))
    assert [r['pair_id'] for r in one]==[r['pair_id'] for r in two]
    assert len(one)==3 and len({r['evaluation_group'] for r in one})==3
    assert all(r['split']!='test' for r in one)


def test_lengths_and_unavailable_families_recorded_and_group_crossing_rejected():
    rows=[row('a','one',length=1000),row('b','two',family='singleton')]
    chosen,audit=select_panel(rows,max_total_length=50)
    assert [r['pair_id'] for r in chosen]==['b']
    assert any(r['length_excluded_pair_ids']==['a'] for r in audit)
    assert any(r['split']=='validation' and r['missing_requested_slots']==1 for r in audit)
    with pytest.raises(ValueError,match='groups overlap'):
        select_panel([row('a','one'),row('b','one','validation')])
