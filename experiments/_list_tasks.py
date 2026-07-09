import json, glob, os
tasks = []
for d in ['standard','adhoc','dm_lineage','amendment','regression','corner_cases']:
    tasks.extend(sorted(glob.glob(f'experiments/tasks/{d}/*.json')))
for f in tasks:
    with open(f, encoding='utf-8') as fh:
        t = json.load(fh)
    tid = t.get("task_id","?")
    gn = t.get("graph_node","?")
    adhoc = t.get("is_adhoc", False)
    tier = t.get("tier","?")
    inh = t.get("adhoc_request",{}).get("inherited_from","")
    print(f"{tid:8s} | {gn:30s} | adhoc={str(adhoc):5s} | tier={tier} | parent={inh}")
