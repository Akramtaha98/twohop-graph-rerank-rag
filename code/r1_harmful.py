import json, collections
from kgrag.multihoprag import load_multihoprag
ex, P = load_multihoprag(n=100000, seed=0)
E = {e['qid']: e for e in ex}
L = lambda n: {r['qid']: r for r in map(json.loads, open('../results_r1/mhrag/%s.jsonl' % n))}
D = L('dense')
for m in ['two_hop', 'two_hop_gate']:
    T = L(m); c = collections.Counter(); out = []
    for q, d in D.items():
        t = T[q]; sup = E[q]['sup_pids']
        lost = [i for i in d['ranked'] if i in sup and i not in t['ranked']]
        new = [i for i in t['ranked'] if i not in d['ranked']]
        if t['recall'] >= d['recall']: continue
        c['harmed'] += 1; c[t['qtype']] += 1
        kept_docs = {P[i]['doc'] for i in d['ranked']}
        c['promoted'] += len([i for i in new if i not in sup])
        c['promoted_same_article_as_dense_top5'] += len([i for i in new if i not in sup and P[i]['doc'] in kept_docs])
        out.append(dict(qid=q, type=t['qtype'], q=E[q]['question'], lost=[P[i].get('title') for i in lost], new=[P[i].get('title') for i in new if i not in sup]))
    print(m, len(D), dict(c))
    json.dump(out, open('../results_r1/mhrag/harmful_%s.json' % m, 'w'), indent=1)
    for o in out[:4]: print(json.dumps(o))
