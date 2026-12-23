import json,subprocess
C='.'  # run from the Microcosm repository root
B='origin/main:packages/microcosm-build/src/microcosm/build/be/'
show=lambda p: json.loads(subprocess.check_output(['git','-C',C,'show',B+p]))
OUT={"name","metadata","ledger_selector","value_operands","period","filter","category_id","hierarchy","notes","source"}
PM=("contract_target_id","reference_set","target_role","precal_use","fact_aggregation","fit_tolerance","geography_level","geography_id","geography_id_aliases","composed_from_level")
LM=("ageing","criticality","geography_vintage","geography_vintage_authority","measure_kind","publisher","source_snapshot","target_period")
K={"activation_status","method_card_row","method_card_status","policy_year_decision",*PM,*LM}
reads={(e['reference_set'],e['name']):e['selector_sha256'] for e in show('reference_inventory.json')['resolved_reads']}
want={'precal_references':lambda r:r['metadata'].get('precal_use')=='quantile_surface:wages','holdout_references':lambda r:r['name'] in('eurostat_d51a_c1_individual_income_tax','onss_worker_personal_contributions','fpb_net_mixed_income'),'diagnostic_references':lambda r:True}
for f,t in want.items():
    for r in show(f+'.json')['target_references']:
        if t(r):
            m=r['metadata']
            print(f,r['name'],m['method_card_row'],'period',r['period'])
            print('  purpose',json.dumps({**{k:v for k,v in r.items() if k not in OUT},**{k:m[k] for k in PM if k in m}}))
            print('  metadata',json.dumps({k:v for k,v in m.items() if k not in K and k!='parking_reason'},ensure_ascii=False))
            print('  sha',reads.get((m['reference_set'],r['name'])))
