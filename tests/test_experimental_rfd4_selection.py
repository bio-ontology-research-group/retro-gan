import copy
import hashlib
import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('supplementary_selection',Path(__file__).parents[1]/'scripts/experimental_rfd4_selection.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def fixture(losses):
    names=['Ec83_development','Eco7_Ec78','ATPase_associated_IA']
    prepared={'cases':[{'case_id':n,'evaluation_group':n,'split':'train'} for n in names]+[{'case_id':'Kva2_IX','evaluation_group':'Kva2_IX','split':'validation'}]}
    seed=int(hashlib.sha256(b'Kva2_IX').hexdigest()[:8],16)
    history=[{'update':i*25,'selection_loss':loss,'cases':[{'case_id':'Kva2_IX','evaluation_group':'Kva2_IX','native_optimized_loss':loss,'noise_grid_results':[{'noise_time':t,'noise_seed':(seed+j)%2**32,'native_optimized_loss':loss} for j,t in enumerate(m.PROTOCOL['validation_time_grid'])]}]} for i,loss in enumerate(losses)]
    n=(len(losses)-1)*25;best=min(range(len(losses)),key=losses.__getitem__)
    report={'status':'completed','capped_resource_pilot':False,'max_updates_this_run':200,'learning_rate':1e-5,'protocol':m.PROTOCOL,'implementation_sha256':m.ENGINE_SHA,'completed_updates':n,'selected_update':best*25,'selected_validation_loss':losses[best],'training_case_draws':[names[i%3] for i in range(n*4)],'both_polymer_gradient_audit':{p:{'gradient_l2':1.,'case_id':names[0]} for p in ['protein','rna']},'initial_adapter_sha256':'a'*64,'final_adapter_sha256':'b'*64,'selected_adapter_state_sha256':('a' if best==0 else 'c')*64,'selected_adapter_is_unchanged_baseline':best==0,'reload_validation_max_loss_difference':0.}
    return report,history,prepared

def test_completed_budget_and_legal_early_stop_and_stepzero():
    for losses in [[9,8,7,6,5,4,3,2,1],[1,1,2,3],[4,3,2,2,3,4]]:
        m.validate_final_history(*fixture(losses))

@pytest.mark.parametrize('change',['interim','budget','gridseed','gridnan','gridmean','group','eval','sha','gradient_eval','missinghistory','wrongwinner','premature'])
def test_rejects_nonfinal_or_tampered_validation(change):
    r,h,p=fixture([9,8,7,6,5,4,3,2,1])
    if change=='interim':r['capped_resource_pilot']=True
    elif change=='budget':r['max_updates_this_run']=25
    elif change=='gridseed':h[0]['cases'][0]['noise_grid_results'][0]['noise_seed']+=1
    elif change=='gridnan':h[0]['cases'][0]['noise_grid_results'][0]['native_optimized_loss']=float('nan')
    elif change=='gridmean':h[0]['cases'][0]['noise_grid_results'][0]['native_optimized_loss']+=1
    elif change=='group':h[0]['cases'][0]['evaluation_group']='Eco8'
    elif change=='eval':h[0]['cases'][0]['case_id']='Eco8'
    elif change=='sha':r['selected_adapter_state_sha256']=None
    elif change=='gradient_eval':r['both_polymer_gradient_audit']['rna']['case_id']='Eco8'
    elif change=='missinghistory':h.pop(1)
    elif change=='wrongwinner':r['selected_update']=0
    elif change=='premature':r,h,p=fixture([3,2])
    with pytest.raises(ValueError):m.validate_final_history(r,h,p)

def test_ties_select_earliest_and_stop_at_three_nonimprovements():
    r,h,p=fixture([3,2,2,2,2]);m.validate_final_history(r,h,p)
    r['selected_update']=100
    with pytest.raises(ValueError):m.validate_final_history(r,h,p)
    with pytest.raises(ValueError):m.validate_final_history(*fixture([1,2,3,4,5]))
