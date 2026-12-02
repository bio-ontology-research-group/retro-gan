import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_rna_geometry_batch as batch


def write(path, value):
    path.write_text(json.dumps(value));return batch.ref(path)


def cached_report():
    return {'structure_sha256':'structure', 'mapping':batch.mapping('R', 100),
            'implementation_sha256':batch.CORE_SHA, 'reader_sha256':batch.READER_SHA,
            'library':{'version':batch.core.BIOTITE_VERSION,'basepairs_source_sha256':batch.core.BASEPAIRS_SHA256},
            'status':'assessed', 'pairs':{'status':'assessed'},'stacking':{'status':'assessed'}}


def test_cache_requires_exact_structure_mapping_source_library_and_success(tmp_path):
    report=cached_report();entry=write(tmp_path/'cache.json', report)
    assert batch.verified_cache(entry, {'sha256':'structure'}, batch.mapping('R',100))==report
    for field,value in [('structure_sha256','other'),('mapping',batch.mapping('R',0)),
                        ('implementation_sha256','other'),('reader_sha256','other'),
                        ('library',{'version':'1.7.0'}),('status','partial'),
                        ('pairs',{'status':'unassessable_library_error'})]:
        entry=write(tmp_path/'cache.json',{**report,field:value})
        with pytest.raises(ValueError,match='Cached graph'):
            batch.verified_cache(entry,{'sha256':'structure'},batch.mapping('R',100))
    (tmp_path/'cache.json').write_text('{}')
    with pytest.raises(ValueError,match='Artifact changed'):batch.checked(entry)


def test_duplicate_or_guessed_mappings_rejected():
    row={'id':'missing','source':None,'mapping':None}
    with pytest.raises(ValueError,match='Duplicate'):batch.validate_rows([row,row])
    with pytest.raises(ValueError,match='guessed'):
        batch.validate_rows([{**row,'mapping':batch.mapping('B',0)}])
    with pytest.raises(ValueError,match='integer'):batch.mapping('B',None)


def test_all_missing_rows_are_retained_and_do_not_call_assessment(tmp_path):
    manifest={'implementation_sha256':batch.sha(batch.__file__), 'refs':{}, 'cache_reports':[],
              'rows':[{'id':str(i),'source':None,'mapping':None,'category':'planned_source'} for i in range(200)],
              'counts':{'planned_source':200},'interpretation':'test_missingness'}
    manifest_path=tmp_path/'manifest.json';write(manifest_path,manifest)
    with patch.object(batch.core,'pinned_backend'),patch.object(batch.core,'assess') as assess:
        batch.run(manifest_path,tmp_path/'output')
    assess.assert_not_called()
    summary=json.loads((tmp_path/'output/summary.json').read_text())
    assert summary['retained_rows']==200
    assert summary['status_counts']=={'unavailable':200}
    assert summary['graph_status_counts']['pairs']=={'unavailable':200}


def test_available_bad_source_retained_unassessable_not_zero_graph(tmp_path):
    source=tmp_path/'structure.cif';source.write_text('changed')
    manifest={'implementation_sha256':batch.sha(batch.__file__),'refs':{},'cache_reports':[],
              'rows':[{'id':'bad','source':{'path':str(source),'sha256':'wrong'},'mapping':batch.mapping('B',0),'category':'planned_source'}],
              'counts':{'planned_source':1},'interpretation':'test'}
    manifest_path=tmp_path/'manifest.json';write(manifest_path,manifest)
    with patch.object(batch.core,'pinned_backend'),patch.object(batch.core,'assess') as assess:
        batch.run(manifest_path,tmp_path/'out')
    assess.assert_not_called()
    row=json.loads((tmp_path/'out/rows.jsonl').read_text())
    assert row['status']=='unassessable' and row['report'] is None


def test_observed_reference_does_not_silently_add_or_drop_atoms(tmp_path):
    observed={'canonical_chain':'B','source_label_chain':'E','full_deposited_sequence_position':4,
              'atom_name':'N1','residue_name':'A','element':'N','xyz':[1.,2.,3.],'occupancy':1.}
    refpath=tmp_path/'observed.jsonl';entry=write(refpath,observed)
    structure=tmp_path/'source.cif';structure.write_text('mock')
    row={'source':batch.ref(structure),'observed_reference':entry,'mapping':batch.mapping('E',0)}
    atoms={('E',4,'N1'):{'residue':'A','element':'N','xyz':[1.,2.,3.],'occupancy':1.}}
    with patch.object(batch.core,'read_atoms',return_value=(atoms,[])):
        batch.verify_observed_reference(row)
        atoms['E',4,'C2']={**atoms['E',4,'N1'],'element':'C'}
        with pytest.raises(ValueError,match='differ'):batch.verify_observed_reference(row)
